"""Private supervised local agent supervisor. Default is read-only preflight.
No automatic arming, no public/unattended control, no model or microphone startup.
"""
from dataclasses import dataclass
from pathlib import Path
import argparse,ctypes,importlib.util,json,math,os,socket,time,uuid,hashlib
ROOT=Path(__file__).resolve().parent
RUNS=ROOT/"training-runs"
STOP=RUNS/"agent-stop.flag"
LOCK=RUNS/"agent-operator.lock"
STATUS=RUNS/"agent-readiness.json"
ROLE=RUNS/"teacher-role-signatures.json"
ACTIONS={"forward","backward","left","right","look_left","look_right","jump","step_jump"}
EXPECTED={**{x:"move_"+x+"_visual" for x in ("forward","backward","left","right")},"look_left":"look_left","look_right":"look_right","jump":"jump_visual","step_jump":"step_jump_observed"}
@dataclass(frozen=True)
class Admission:
    muse_released:bool=False
    private_solo:bool=False
    owner_present:bool=False
    gameplay_visible:bool=False
    clear_floor:bool=False
    manual_stop_ready:bool=False
    def allowed(self):
        return all(x is True for x in self.__dict__.values())
class Lease:
    """Single cooperative local owner. The file is not itself permission."""
    def __init__(self,path=LOCK):self.path=path;self.file=None
    def __enter__(self):
        import msvcrt
        self.path.parent.mkdir(exist_ok=True);self.file=self.path.open("a+b")
        try:
            if self.file.seek(0,2)==0:self.file.write(b"0");self.file.flush()
            self.file.seek(0);msvcrt.locking(self.file.fileno(),msvcrt.LK_NBLCK,1)
        except BaseException:self.file.close();self.file=None;raise RuntimeError("another agent/teacher owns the cooperative lease")
        return self
    def __exit__(self,*args):
        import msvcrt
        if self.file:
            self.file.seek(0);msvcrt.locking(self.file.fileno(),msvcrt.LK_UNLCK,1);self.file.close();self.file=None
def health():
    from core import local_request
    d={}
    for k,p in (("muse",23865),("vision",23866),("tts",50024)):
        try:local_request(p,"/health",timeout=.5,cap=4096);d[k]="ready"
        except Exception:d[k]="offline"
    return d
def memory_mib():
    if os.name!="nt":return None
    class M(ctypes.Structure):
        _fields_=[("length",ctypes.c_uint32),("load",ctypes.c_uint32)]+[(x,ctypes.c_uint64) for x in ("total","avail","page","apage","virtual","avirtual","extended")]
    m=M();m.length=ctypes.sizeof(m)
    return round(m.avail/1048576) if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m)) else None
def game_status():
    try:
        from live_replay import window,listener_matches
        h,p=window()
        return {"window":True,"foreground":ctypes.windll.user32.GetForegroundWindow()==h,"osc_listener":bool(listener_matches(p))}
    except Exception:return {"window":False,"foreground":False,"osc_listener":False}
def preflight():
    import sys
    sys.path.insert(0,str(ROOT/"deps"))
    packages={k:importlib.util.find_spec(k) is not None for k in ("cv2","numpy","windows_capture","PIL","faster_whisper","sounddevice","winrt")}
    g=game_status();ram=memory_mib()
    try:
        import urllib.request
        with urllib.request.urlopen("http://127.0.0.1:8765/api/state",timeout=.5) as r:dash=r.status==200
    except Exception:dash=False
    d={"version":"0.12.0","state":"WAIT_HANDOFF","packages":packages,"services":health(),"game":g,"available_ram_mib":ram,"dashboard_loopback":dash,"stop_requested":STOP.exists(),"input_sent":False,"live_motion_authorized":False,"required_handoff":["Muse finished and desktop released","private solo instance","owner supervising","gameplay visible and clear floor","manual stop ready"]}
    from connection_state import current as connection
    d["connection_state"]=connection()["state"]
    d["vlm_model_files"]=all((Path.home()/"Qwen3-VL-K16"/n).is_file() for n in ("Qwen3VL-2B-Instruct-Q4_K_M.gguf","mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf"))
    d["base_ready"]=bool(all(packages.values()) and g["window"] and g["osc_listener"] and d["connection_state"]=="IN_WORLD" and ram is not None and ram>=2048 and not d["stop_requested"])
    return d
def curriculum_plan(records):
    from live_learning import aggregate
    data=aggregate(records)
    tasks=[]
    for names,label in [(("osc_quick_menu_toggle",),"menu"),(("osc_look_left","osc_look_right","continuous_scan_left","continuous_scan_right"),"view"),(("osc_move_forward","osc_move_backward","osc_move_left","osc_move_right"),"translation")]:
        vals=[data[n] for n in names if n in data]
        tasks.append({"lesson":label,"attempts":sum(v["attempts"] for v in vals),"verified":sum(v["visual_verified"] for v in vals),"uncertain":sum(v["attempts"]-v["visual_verified"] for v in vals),"next":"teacher_confirm_then_student","metric":False})
    tasks.sort(key=lambda x:(x["verified"],-x["uncertain"]))
    return {"lessons":tasks,"recommendation":tasks[0]["lesson"],"next_live_action":"none_before_handoff","motion_authorized":False}
def local_records():
    try:return [json.loads(x) for x in (RUNS/"live-replay-evidence.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    except (OSError,ValueError):return []
def expected_route(route):
    if not 1<=len(route)<=4 or any(x not in ACTIONS for x in route):raise ValueError("route is not one teacher-cleared bounded segment")
    if any(x in ("jump","step_jump") for x in route) and len(route)!=1:raise ValueError("jump must be an individually inspected trial")
    return [EXPECTED[x] for x in route]
def execute_segment(route,admission,observe,act,*,clock=time.monotonic,stop=lambda:False,deadline=20):
    """Finite feedback loop; rejects before each action and stops on first uncertain result.
    observe/act are injected for deterministic tests; no unattended loop.
    """
    expected=expected_route(route)
    if not admission.allowed():return {"state":"WAIT_HANDOFF","attempts":0,"matched":0,"input_sent":False,"reason":"fresh handoff missing"}
    if not 1<=deadline<=25:raise ValueError("invalid deadline")
    t0=clock();rows=[]
    for action,pred in zip(route,expected):
        if stop() or clock()-t0>deadline:return {"state":"STOPPED","attempts":len(rows),"matched":sum(r["grade"]=="matched" for r in rows),"input_sent":bool(rows),"reason":"stop/deadline","rows":rows}
        try:obs=observe()
        except Exception:obs={}
        if not (obs.get("foreground") is True and obs.get("osc_listener") is True and obs.get("stable") is True and obs.get("gameplay") is True):
            return {"state":"REVIEW","attempts":len(rows),"matched":sum(r["grade"]=="matched" for r in rows),"input_sent":bool(rows),"reason":"fresh game observation failed","rows":rows}
        if stop() or clock()-t0>deadline:return {"state":"STOPPED","attempts":len(rows),"matched":sum(r["grade"]=="matched" for r in rows),"input_sent":bool(rows),"reason":"stop/deadline","rows":rows}
        # Any exception could have occurred after an input; forbid retries and don't invent evidence.
        try:r=act(action)
        except Exception:return {"state":"REVIEW","attempts":len(rows),"matched":sum(r["grade"]=="matched" for r in rows),"input_sent":bool(rows),"possible_input":True,"reason":"pulse interrupted; verify neutral before continuing","rows":rows}
        coverage=float(r.get("tracking_coverage",0));max_gap=r.get("max_missing_pairs",999)
        ok=r.get("actual")==pred and r.get("stop") is True and math.isfinite(coverage) and coverage>=.85 and type(max_gap) is int and max_gap<=3
        rows.append({"terrain":r.get("terrain"),"action":action,"expected":pred,"actual":r.get("actual","unknown"),"grade":"matched" if ok else "unverified","stop":r.get("stop") is True,"tracking_coverage":coverage if math.isfinite(coverage) else 0})
        if not ok:return {"state":"REVIEW","attempts":len(rows),"matched":sum(x["grade"]=="matched" for x in rows),"input_sent":True,"reason":"prediction or neutral unverified","rows":rows}
    return {"state":"COMPLETE_SEGMENT","attempts":len(rows),"matched":len(rows),"input_sent":bool(rows),"metric":False,"rows":rows}
def role_signature(frame):
    import numpy as np
    if frame.shape!=(120,160) or not np.isfinite(frame).all():raise ValueError("invalid frame")
    # 49 coarse mean values, not an image, private calibration only.
    return frame[30:100,45:115].reshape(7,10,7,10).mean((1,3)).ravel()
def role_classify(sig,g,m):
    import numpy as np
    g=np.asarray(g);m=np.asarray(m);sig=np.asarray(sig)
    if any(x.shape!=(49,) or not np.isfinite(x).all() for x in (g,m,sig)):return "unknown"
    sep=float(np.median(np.abs(g-m)));dg=float(np.median(np.abs(sig-g)));dm=float(np.median(np.abs(sig-m)))
    if sep<.030 or min(dg,dm)>max(.025,sep*.45) or abs(dg-dm)<max(.015,sep*.30):return "unknown"
    return "gameplay" if dg<dm else "quick_menu"
def world_hash(world):return hashlib.sha256(world.encode("utf-8")).hexdigest()
def record_role(role,world,admission):
    """Teacher manually displays and confirms each screen; capture only after explicit handoff."""
    if not admission.allowed() or STOP.exists():raise RuntimeError("handoff/stop latch")
    if role not in ("gameplay","quick_menu"):raise ValueError("invalid role")
    import numpy as np
    from live_replay import window
    from capture_wgc import collect
    with Lease():
        hwnd,pid=window();frames,_,_=collect(4,size=(160,120));sig=role_signature(np.median(np.stack(frames),axis=0))
        if float(np.median(np.abs(frames[-1]-frames[0])))>.025:raise RuntimeError("role capture unstable")
        try:
            d=json.loads(ROLE.read_text(encoding="utf-8"))
            if d.get("world")!=world_hash(world) or d.get("pid")!=pid or not 0<=time.time()-d.get("updated",0)<=600:d={}
        except (OSError,ValueError,TypeError):d={}
        d.update({"world":world_hash(world),"pid":pid,"updated":time.time()});d[role]=sig.tolist()
        if "gameplay" in d and "quick_menu" in d:
            if role_classify(d["gameplay"],d["gameplay"],d["quick_menu"])!="gameplay" or role_classify(d["quick_menu"],d["gameplay"],d["quick_menu"])!="quick_menu":
                raise RuntimeError("teacher screens not sufficiently distinct; redo")
        tmp=ROLE.with_suffix(".tmp");tmp.write_text(json.dumps(d),encoding="utf-8");tmp.replace(ROLE)
        return {"role_recorded":role,"calibration_complete":("gameplay" in d and "quick_menu" in d),"input_sent":False}
def real_segment(route,admission,world,duration_ms=100,map_enabled=True):
    """Owner-present private-only route. Current world-bound calibration required."""
    if not admission.allowed():raise RuntimeError("fresh handoff required")
    if "step_jump" in route and map_enabled:raise ValueError("step jump requires no-map until teacher confirms landing")
    if "jump" in route and (duration_ms!=100 or map_enabled):raise ValueError("jump requires 100ms and no-map")
    if duration_ms not in (100,150,200):raise ValueError("teacher-cleared pulse maximum 200ms")
    from live_replay import window,listener_matches,append
    from capture_wgc import collect
    from continuous_motion import pulse
    import numpy as np
    if STOP.exists():raise RuntimeError("stop latch set")
    with Lease():
        h,pid=window()
        from ui_role import ROLE as HUD_ROLE,current as hud_role
        from connection_state import current as connection
        d=json.loads(HUD_ROLE.read_text(encoding="utf-8"))
        if d.get("world")!=world_hash(world) or d.get("pid")!=pid or not 0<=time.time()-d.get("updated",0)<=600 or "gameplay" not in d or "quick_menu" not in d:raise RuntimeError("fresh world-bound teacher HUD signature required")
        def admit():
            try:return bool(connection()["state"]=="IN_WORLD" and connection()["epoch"]==d.get("epoch") and not STOP.exists() and window()==(h,pid) and ctypes.windll.user32.GetForegroundWindow()==h and time.time()-d["updated"]<=600)
            except Exception:return False
        def observe():
            if not admit() or not listener_matches(pid):return {}
            state=hud_role(world)
            if state!="gameplay":return {"gameplay":False}
            frames,_,_=collect(4,size=(160,120));before,after=frames[0],frames[-1]
            stable=float(np.median(np.abs(after-before)))<.025
            return {"foreground":admit(),"osc_listener":True,"stable":stable,"gameplay":state=="gameplay"}
        from smoke_live_landmark import frame
        from sparse_world_map import SparseMap
        from vision_motion import match_background
        if not admit():raise RuntimeError("desktop handoff no longer active")
        origin=frame();local_map=SparseMap(world) if map_enabled else None
        if local_map:local_map.add("start",origin)
        last="start";mapped=0;route_started=time.monotonic()
        def act(action):
            nonlocal last,mapped
            if action.startswith("look_"):r,after,perf=pulse(action[5:],kind="look",duration=.075,admit=admit)
            elif action=="step_jump":r,after,perf=pulse("forward",kind="step_jump",duration=duration_ms/1000,admit=admit)
            else:r,after,perf=pulse(action,kind="move",duration=duration_ms/1000,admit=admit)
            if action=="jump":
                from terrain_guard import grade_vertical
                r["terrain"]=grade_vertical(r)
            verdict="matched" if r.get("actual")==EXPECTED[action] and r.get("stop") is True and r.get("tracking_coverage",0)>=.85 and r.get("max_missing_pairs",999)<=3 else "unverified"
            if verdict=="matched" and local_map is not None:
                try:
                    name=f"view-{mapped+1}";local_map.add(name,after,from_name=last);last=name;mapped+=1
                except ValueError:
                    r["actual"]="unknown";r["map_failure"]=True;verdict="unverified"
            append({"source":"tool_live","observer":"supervised_agent","id":uuid.uuid4().hex,"action":"osc_"+("move_"+action if not action.startswith("look_") else action),"before":"gameplay","predicted":EXPECTED[action],"actual":r.get("actual","unknown"),"grade":verdict,"input_sent":True,"capture_before_after":True,"live_motion":not action.startswith("look_"),"metric_position":False,"scores":r,"performance":perf,"record":"observer_verdict"})
            return r
        result=execute_segment(route,admission,observe,act,stop=STOP.exists,deadline=20)
        result["survey_keyframes"]=len(local_map.frames) if local_map else 0;result["survey_edges"]=len(local_map.edges) if local_map else 0
        if mapped and local_map:
            local_map.save(RUNS/("route-survey-"+uuid.uuid4().hex[:8]+".npz"))
        if result["state"]=="COMPLETE_SEGMENT" and all(x in ("forward","backward","left","right") for x in route) and route.count("forward")==route.count("backward") and route.count("left")==route.count("right"):
            # Closure is measured only after every visually verified segment stops.
            final=frame();m=match_background(origin,final)
            if m is not None:
                a,b,ratio=m;err=float(np.median(np.linalg.norm(b-a,axis=1)))
                closure={"median_pixel_error":round(err,3),"reference_inliers":len(a),"inlier_fraction":round(ratio,3),"visual_closure":err<=3 and len(a)>=40 and ratio>=.75}
            else:closure={"visual_closure":False}
            result["closure"]=closure
            summary={"duration_ms_per_step":duration_ms,"steps_per_leg":1,"route":route,"completed":True,"attempts":result["attempts"],"matched":result["matched"],"duration_s":round(time.monotonic()-route_started,3),"metric":False,"closure":closure}
            with (RUNS/"loop-results.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(summary)+"\n")
        return result
def publish(d):
    # Only categorical readiness/statistics. Never world name, local path, image or transcript.
    RUNS.mkdir(exist_ok=True)
    tmp=STATUS.with_suffix(".tmp");tmp.write_text(json.dumps(d,allow_nan=False),encoding="utf-8");tmp.replace(STATUS)
def main():
    p=argparse.ArgumentParser();sub=p.add_subparsers(dest="task",required=True)
    c=sub.add_parser("check");c.add_argument("--save",action="store_true")
    sub.add_parser("plan")
    s=sub.add_parser("rehearse");s.add_argument("--world",required=True);s.add_argument("--route",nargs="+",choices=sorted(ACTIONS),required=True);s.add_argument("--duration-ms",type=int,choices=(100,150,200),default=100);s.add_argument("--no-map",action="store_true",help="Use for mirror/uncertain environmental views")
    t=sub.add_parser("teach-role");t.add_argument("--world",required=True);t.add_argument("--role",choices=("gameplay","quick_menu"),required=True)
    for target in (s,t):
        for k in ("muse-released","private-solo","owner-present","gameplay-visible","clear-floor","manual-stop-ready"):target.add_argument("--"+k,action="store_true")
    a=p.parse_args()
    if a.task=="check":
        d=preflight()
        if a.save:publish(d)
    elif a.task=="plan":d=curriculum_plan(local_records())
    else:
        ctx=Admission(a.muse_released,a.private_solo,a.owner_present,a.gameplay_visible,a.clear_floor,a.manual_stop_ready)
        if not ctx.allowed():p.error("fresh owner handoff and teacher-cleared route required")
        d=record_role(a.role,a.world,ctx) if a.task=="teach-role" else real_segment(a.route,ctx,a.world,a.duration_ms,not a.no_map)
    print(json.dumps(d,allow_nan=False))
if __name__=="__main__":main()
