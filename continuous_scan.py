import argparse,json,time,uuid
from pathlib import Path
from continuous_motion import pulse
from smoke_live_landmark import frame
from sparse_world_map import SparseMap
from live_replay import append
from live_curriculum import ask_gpt
def main():
    p=argparse.ArgumentParser();p.add_argument("--steps",type=int,default=3);p.add_argument("--direction",choices=("right","left"),default="right")
    p.add_argument("--private-solo",action="store_true");p.add_argument("--owner-present",action="store_true");p.add_argument("--gameplay-visible",action="store_true")
    a=p.parse_args()
    if not(1<=a.steps<=6 and a.private_solo and a.owner_present and a.gameplay_visible):p.error("fresh private gameplay required")
    m=SparseMap("VRChat Home - continuous visual survey");m.add("view-0",frame());name="view-0";results=[];start=time.monotonic()
    for i in range(a.steps):
        r,after,perf=pulse(a.direction);expected="look_"+a.direction
        ok=r["actual"]==expected and r["stop"]
        d={"source":"tool_live","observer":"wgc_continuous_tracking","id":uuid.uuid4().hex,"action":"continuous_scan_"+a.direction,"before":"gameplay","predicted":expected,"actual":r["actual"],"grade":"matched" if ok else "unverified","input_sent":True,"capture_before_after":True,"live_motion":False,"view_rotation":True,"scores":r,"performance":perf,"record":"observer_verdict"}
        append(d);results.append(d)
        if not ok:ask_gpt("continuous scan motion or stop unverified",r);break
        try:
            match=m.locate(after)
            if match["state"]=="landmark_match" and match.get("inliers",0)>=110:name=match["name"]
            else:
                new=f"view-{i+1}";m.add(new,after,from_name=name);name=new
        except ValueError:ask_gpt("continuous map insufficient features",{});break
    path=Path(__file__).parent/"training-runs"/("continuous-survey-"+uuid.uuid4().hex[:8]+".npz");m.save(path)
    print(json.dumps({"attempts":len(results),"matched":sum(r["grade"]=="matched" for r in results),"elapsed_s":round(time.monotonic()-start,3),"keyframes":len(m.frames),"edges":len(m.edges),"descriptor_bytes":m.memory_bytes(),"results":[{"grade":r["grade"],"flow":r["scores"],"perf":r["performance"]} for r in results]}))
if __name__=="__main__":main()
