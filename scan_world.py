"""Bounded private-world visual survey using verified right/left yaw only.
Builds nonmetric keyframe memory; no translation or automatic public behavior.
"""
import argparse,time,json,socket,uuid
from pathlib import Path
from smoke_live_landmark import frame
from sparse_world_map import SparseMap
from vision_motion import flow
from live_replay import window,listener_matches,digital_look_once,append
from live_curriculum import ask_gpt
def main():
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=3);p.add_argument("--direction",choices=("left","right"),default="right")
    p.add_argument("--private-solo",action="store_true");p.add_argument("--owner-present",action="store_true");p.add_argument("--gameplay-visible",action="store_true")
    a=p.parse_args()
    if not(1<=a.steps<=6 and a.private_solo and a.owner_present and a.gameplay_visible):p.error("bounded fresh private gameplay required")
    m=SparseMap("VRChat Home - private visual survey");f=frame();m.add("view-0",f);last="view-0";results=[];start=time.monotonic()
    for i in range(1,a.steps+1):
        baseline=frame()
        if flow(f,baseline)["direction"]!="stationary":ask_gpt("survey baseline moved or feature poor",{});break
        _,pid=window()
        if not listener_matches(pid):raise RuntimeError("OSC unavailable")
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
            digital_look_once(lambda p:sock.sendto(p,("127.0.0.1",9000)),a.direction)
        new=frame();still=frame()
        moving=flow(baseline,new);stop=flow(new,still);expected="look_"+a.direction
        ok=moving["direction"]==expected and stop["direction"]=="stationary"
        r={"source":"tool_live","observer":"wgc_scan","id":uuid.uuid4().hex,"action":"survey_"+a.direction,"before":"gameplay","predicted":expected,"actual":moving["direction"],"grade":"matched" if ok else "unverified","input_sent":True,"capture_before_after":True,"live_motion":False,"view_rotation":True,"scores":moving,"stop":stop,"record":"observer_verdict"}
        append(r);results.append(r)
        if not ok:ask_gpt("survey rotation unverified",{"flow":moving,"stop":stop});break
        # New viewpoint if previous landmark not recovered with strong overlap.
        try:
            match=m.locate(still)
            if match["state"]=="landmark_match" and match.get("inliers",0)>=110:
                last=match["name"]
            else:
                name=f"view-{i}";m.add(name,still,from_name=last);last=name
        except ValueError:ask_gpt("not enough static features",{});break
        f=still
    path=Path(__file__).parent/"training-runs"/("visual-survey-"+uuid.uuid4().hex[:8]+".npz");m.save(path)
    print(json.dumps({"attempts":len(results),"matched":sum(r["grade"]=="matched" for r in results),"keyframes":len(m.frames),"edges":len(m.edges),"descriptor_bytes":m.memory_bytes(),"saved_bytes":path.stat().st_size,"elapsed_s":round(time.monotonic()-start,3),"metric":False,"results":[{"action":r["action"],"grade":r["grade"],"inliers":r["scores"].get("inliers",0)} for r in results]}))
if __name__=="__main__":main()
