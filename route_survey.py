"""Teacher-cleared route survey: bounded supervised moves, local map only."""
import argparse,json,time,uuid
from pathlib import Path
from smoke_live_landmark import frame
from sparse_world_map import SparseMap
from continuous_motion import pulse
from live_replay import append
from live_curriculum import ask_gpt
def main():
    p=argparse.ArgumentParser();p.add_argument("--world",required=True);p.add_argument("--route",nargs="+",required=True,choices=("forward","backward","left","right"))
    for k in ("private-solo","owner-present","gameplay-visible","floor-clear","manual-stop-ready"):p.add_argument("--"+k,action="store_true")
    a=p.parse_args()
    if not(1<=len(a.route)<=4 and a.private_solo and a.owner_present and a.gameplay_visible and a.floor_clear and a.manual_stop_ready):p.error("fresh teacher-cleared route segment required")
    m=SparseMap(a.world);m.add("start",frame());last="start";results=[]
    for i,direction in enumerate(a.route):
        r,im,perf=pulse(direction,kind="move",duration=.20)
        expected="move_"+direction+"_visual";ok=r["actual"]==expected and r["stop"]
        row={"source":"tool_live","observer":"wgc_route_survey","id":uuid.uuid4().hex,"action":"survey_move_"+direction,"predicted":expected,"actual":r["actual"],"grade":"matched" if ok else "unverified","input_sent":True,"capture_before_after":True,"live_motion":True,"metric_position":False,"scores":r,"performance":perf,"record":"observer_verdict"}
        append(row);results.append(row)
        if not ok:ask_gpt("survey translation uncertain",r);break
        try:
            loc=m.locate(im)
            if loc["state"]=="landmark_match" and loc.get("inliers",0)>=110:last=loc["name"]
            else:
                name=f"view-{i+1}";m.add(name,im,from_name=last);last=name
        except ValueError:ask_gpt("survey feature map uncertain",{});break
    path=Path(__file__).parent/"training-runs"/("route-survey-"+uuid.uuid4().hex[:8]+".npz");m.save(path)
    print(json.dumps({"attempts":len(results),"matched":sum(x["grade"]=="matched" for x in results),"keyframes":len(m.frames),"edges":len(m.edges),"metric":False}))
if __name__=="__main__":main()
