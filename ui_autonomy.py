"""Bounded UI planner: local Muse is advisory, deterministic gate owns all input.
Default/replay mode never sends OSC. Live mode requires fresh private solo handoff.
"""
from dataclasses import dataclass
import argparse,json,time,uuid,math

ACTIONS=("OPEN_QUICK_MENU","CLOSE_QUICK_MENU","OBSERVE","WAIT")
EXPECTED={"OPEN_QUICK_MENU":("gameplay","quick_menu"),"CLOSE_QUICK_MENU":("quick_menu","gameplay")}

@dataclass(frozen=True)
class Snapshot:
    role:str
    epoch:str
    pid:int
    generation:str
    stamp:float
    ready:bool
    def valid(self,now):
        return (self.ready is True and self.role in ("gameplay","quick_menu") and
                bool(self.epoch and self.generation) and self.pid>0 and
                math.isfinite(self.stamp) and 0<=now-self.stamp<=4)
    def context(self):
        return (self.role,self.epoch,self.pid,self.generation)

def choices(s):
    action="OPEN_QUICK_MENU" if s.role=="gameplay" else "CLOSE_QUICK_MENU"
    return (action,"OBSERVE","WAIT")

def rule(s,allowed):
    return allowed[0]

def muse(s,allowed,request=None):
    from core import local_request
    request=request or local_request
    # Only categorical local observation. No pixels, OCR, names, chat, arbitrary commands.
    if not allowed or allowed[0] not in EXPECTED or any(a not in ACTIONS for a in allowed):raise ValueError("invalid allowlist")
    target=EXPECTED[allowed[0]][1]
    prompt=("You are a local UI decision adviser. Choose exactly one listed token. "
            "Task: one verified quick-menu transition. The screen role is already confirmed by the local sensor. No extra inspection is necessary. "
            "Observed role: "+s.role+". Desired next role: "+target+
            ". Correct transition when the role is verified: "+allowed[0]+". Choose OBSERVE or WAIT only if the state is uncertain. Allowed: "+", ".join(allowed)+".\nAction: ")
    grammar="root ::= "+" | ".join(json.dumps(a) for a in allowed)
    raw=request(23865,"/completion",{"prompt":prompt,"grammar":grammar,
          "n_predict":16,"temperature":0.0,"stream":False,"cache_prompt":True},timeout=20,cap=16384)
    d=json.loads(raw);a=d.get("content")
    if not isinstance(a,str) or a.strip() not in allowed:raise ValueError("invalid planner response")
    return a.strip()

def run_cycle(observe,plan,act,*,clock=time.monotonic,budget=25,stop=lambda:False):
    """One decision at most; after inference recapture, compare epoch/role, then score.
    Errors during act may have occurred after a pulse: do not retry.
    """
    if not 0<budget<=25:raise ValueError("bounded budget")
    start=clock();request_id=uuid.uuid4().hex
    def result(state,reason,**extra):
        return dict(state=state,reason=reason,request_id=request_id,input_sent=False,**extra)
    def fresh():
        s=observe()
        if not isinstance(s,Snapshot) or not s.valid(clock()):raise ValueError("unstable observation")
        return s
    if stop():return result("STOPPED","stop latch")
    try:s=fresh()
    except Exception:return result("REVIEW","initial observation unavailable")
    allowed=choices(s)
    try:a=plan(s,allowed)
    except Exception:return result("REVIEW","planner unavailable or invalid")
    elapsed=round(clock()-start,3)
    if stop() or clock()-start>budget:return result("STOPPED","decision expired or stop latch",decision_s=elapsed)
    if not isinstance(a,str) or a not in allowed:return result("REVIEW","action not allowed",decision_s=elapsed)
    if a not in EXPECTED:return result("WAIT","adviser requested observation/wait",action=a,decision_s=elapsed)
    try:f=fresh()
    except Exception:return result("REVIEW","fresh observation unavailable",decision_s=elapsed)
    if f.context()!=s.context() or stop() or clock()-start>budget:
        return result("REVIEW","context changed during decision",decision_s=elapsed)
    try:
        # Callback must recheck admission immediately before its sole nonzero pulse.
        after=act(a,f,start+budget)
    except Exception:
        return result("REVIEW","act interrupted; no retry",possible_input=True,action=a,decision_s=elapsed)
    if (isinstance(after,Snapshot) and after.valid(clock()) and
        after.context()[1:]==f.context()[1:] and after.role==EXPECTED[a][1] and not stop()):
        return {"state":"VERIFIED","action":a,"input_sent":True,"decision_s":elapsed,"request_id":request_id}
    return {"state":"REVIEW","reason":"post-action role or context unverified; no retry",
            "action":a,"input_sent":True,"decision_s":elapsed,"request_id":request_id}

def replay(planner):
    """Local model or deterministic planner, with synthetic state and no actuator."""
    rows=[]
    for role in ("gameplay","quick_menu"):
        s=Snapshot(role,"replay",1,"replay",time.monotonic(),True)
        t=time.monotonic()
        try:
            a=planner(s,choices(s));ok=a==choices(s)[0]
            rows.append({"role":role,"action":a if a in ACTIONS else "INVALID",
                         "matched":ok,"seconds":round(time.monotonic()-t,3)})
        except Exception:
            rows.append({"role":role,"action":"UNAVAILABLE","matched":False,"seconds":round(time.monotonic()-t,3)})
    return {"source":"synthetic_replay","rows":rows,"input_sent":False}

def live(world,permit,planner,cycles):
    """Private solo, owner present. Lease held for the entire bounded session."""
    import socket
    from agent_supervisor import Lease,STOP
    from autonomous_controller import Live,AUTO_STOP
    from live_replay import menu_once,packet,listener_matches,append
    from ui_role import current as hud_role
    if not 1<=cycles<=4:raise ValueError("max four actions")
    with Lease():
        l=Live(world,permit);gen=uuid.uuid4().hex
        deadline=time.monotonic()+120
        def stop():return STOP.exists() or AUTO_STOP.exists() or time.monotonic()>=deadline or not l.admit()
        def observe():
            if stop() or not listener_matches(l.pid):raise RuntimeError("admission lost")
            role=hud_role(world)
            ready=not stop() and listener_matches(l.pid)
            return Snapshot(role,l.epoch,l.pid,gen,time.monotonic(),ready)
        def act(a,before,expires):
            # Recapture once more at the actuator boundary. Only toggle if correct role.
            now=observe()
            if now.context()!=before.context() or now.role!=EXPECTED[a][0] or not now.valid(time.monotonic()) or time.monotonic()>expires:
                raise RuntimeError("role changed at actuator")
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
                def send(p):
                    if p==packet(1) and (stop() or time.monotonic()>expires or not listener_matches(l.pid) or time.monotonic()>expires or stop()):
                        raise RuntimeError("admission lost before toggle")
                    sock.sendto(p,("127.0.0.1",9000))
                menu_once(send)
            time.sleep(.25)
            return observe()
        rows=[]
        for _ in range(cycles):
            r=run_cycle(observe,planner,act,stop=stop,budget=25)
            rows.append(r)
            if r.get("input_sent") or r.get("possible_input"):
                a=r.get("action")
                before,expected=EXPECTED[a]
                append({"source":"tool_live","observer":"ui_autonomy",
                    "id":uuid.uuid4().hex,"action":"osc_quick_menu_toggle","before":before,
                    "predicted":expected,"actual":expected if r["state"]=="VERIFIED" else "unknown",
                    "grade":"matched" if r["state"]=="VERIFIED" else "unverified",
                    "input_sent":r.get("input_sent",False),"possible_input":r.get("possible_input",False),
                    "capture_before_after":r["state"]=="VERIFIED","live_motion":False,
                    "metric_position":False,"record":"observer_verdict"})
            if r["state"]!="VERIFIED":break
        return {"source":"private_supervised","verified":sum(x["state"]=="VERIFIED" for x in rows),"rows":rows}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--planner",choices=("rules","muse"),default="rules")
    p.add_argument("--execute",action="store_true")
    p.add_argument("--world")
    p.add_argument("--cycles",type=int,default=2)
    for k in ("muse-released","private-solo","owner-present","gameplay-visible","clear-floor","manual-stop-ready"):p.add_argument("--"+k,action="store_true")
    a=p.parse_args();planner=muse if a.planner=="muse" else rule
    if a.execute:
        from agent_supervisor import Admission
        permit=Admission(a.muse_released,a.private_solo,a.owner_present,a.gameplay_visible,a.clear_floor,a.manual_stop_ready)
        if not a.world or not permit.allowed():p.error("fresh private supervised handoff required")
        result=live(a.world,permit,planner,a.cycles)
    else:result=replay(planner)
    print(json.dumps(result,allow_nan=False))
if __name__=="__main__":main()
