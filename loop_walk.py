"""Private, supervised short rectangle calibration. Not a public navigation bot.
Only pre-observed flat space, bounded digital inputs, first uncertainty stops.
Without world telemetry, loop closure is visual, not proof of exact coordinates.
"""
import argparse,json,time,uuid,numpy as np
from smoke_live_landmark import frame
from continuous_motion import pulse
from sparse_world_map import SparseMap
from vision_motion import match_background,flow
from live_replay import append
from live_curriculum import ask_gpt
def main():
    p=argparse.ArgumentParser();p.add_argument("--reverse",action="store_true");p.add_argument("--duration-ms",type=int,default=100,choices=(100,150,200));p.add_argument("--steps-per-leg",type=int,default=1,choices=(1,2))
    for k in ("private-solo","owner-present","gameplay-visible","floor-clear","manual-stop-ready"):p.add_argument("--"+k,action="store_true")
    a=p.parse_args()
    if not(a.private_solo and a.owner_present and a.gameplay_visible and a.floor_clear and a.manual_stop_ready):p.error("fresh supervised flat floor required")
    origin=frame();baseline=frame()
    if flow(origin,baseline)["direction"]!="stationary":raise RuntimeError("start not stable")
    m=SparseMap("VRChat Home - private closed loop");m.add("origin",origin)
    route=("forward","left","backward","right") if a.reverse else ("forward","right","backward","left")
    route=tuple(d for d in route for _ in range(a.steps_per_leg))
    results=[];start=time.monotonic()
    for direction in route:
        r,after,perf=pulse(direction,kind="move",duration=a.duration_ms/1000)
        expected="move_"+direction+"_visual";ok=r["actual"]==expected and r["stop"]
        d={"source":"tool_live","observer":"wgc_supervised_loop","id":uuid.uuid4().hex,"action":"osc_move_"+direction,"before":"gameplay","predicted":expected,"actual":r["actual"],"grade":"matched" if ok else "unverified","input_sent":True,"capture_before_after":True,"live_motion":True,"metric_position":False,"scores":r,"performance":perf,"record":"observer_verdict"}
        append(d);results.append(d)
        if not ok:ask_gpt("loop step direction or neutral uncertain",{"action":direction,"scores":r});break
    final=frame();match=match_background(origin,final)
    if match is not None:
        xy1,xy2,ratio=match;err=float(np.median(np.linalg.norm(xy2-xy1,axis=1)))
        loop={"median_pixel_error":round(err,3),"reference_inliers":len(xy1),"inlier_fraction":round(ratio,3),"landmark":m.locate(final),"visual_closure":len(results)==len(route) and all(x["grade"]=="matched" for x in results) and err<=3.}
    else:loop={"visual_closure":False,"reason":"no consistent origin features"}
    summary={"duration_ms_per_step":a.duration_ms,"steps_per_leg":a.steps_per_leg,"route":route,"completed":len(results)==len(route) and all(x["grade"]=="matched" for x in results),"attempts":len(results),"matched":sum(x["grade"]=="matched" for x in results),"duration_s":round(time.monotonic()-start,3),"metric":False,"closure":loop,"results":[{"action":x["action"],"grade":x["grade"],"scores":x["scores"]} for x in results]}
    from pathlib import Path
    with (Path(__file__).parent/"training-runs"/"loop-results.jsonl").open("a",encoding="utf-8") as f:f.write(json.dumps(summary)+"\n")
    print(json.dumps(summary))
if __name__=="__main__":main()
