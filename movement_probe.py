"""Single supervised movement calibration. No path following and no auto-repeat.
A fresh teacher-verified clear floor is required. Metric success is not inferred
from pixels; the observation can be used for a subsequent reviewed lesson.
"""
import argparse,time,uuid,json
from continuous_motion import pulse
from live_replay import append
from live_curriculum import ask_gpt
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--direction",required=True,choices=("forward","backward","left","right","jump"))
    p.add_argument("--duration-ms",type=int,default=100,choices=(100,150,200))
    for k in ("private-solo","owner-present","gameplay-visible","floor-clear","manual-stop-ready"):p.add_argument("--"+k,action="store_true")
    a=p.parse_args()
    if not(a.private_solo and a.owner_present and a.gameplay_visible and a.floor_clear and a.manual_stop_ready):p.error("fresh supervised clear floor and manual stop must be confirmed")
    result,_,perf=pulse(a.direction,kind="move",duration=a.duration_ms/1000)
    d={"source":"tool_live","observer":"wgc_supervised_movement_calibration","id":uuid.uuid4().hex,"action":"osc_move_"+a.direction,"time":time.time(),"before":"gameplay","predicted":("jump_visual" if a.direction=="jump" else "move_"+a.direction+"_visual"),"actual":result["actual"],"grade":"matched" if result["actual"]==("jump_visual" if a.direction=="jump" else "move_"+a.direction+"_visual") and result["stop"] else "unverified","capture_before_after":True,"input_sent":True,"live_motion":True,"metric_position":False,"scores":result,"performance":perf}
    append(d);print(json.dumps(d))
    if not result["stop"]:ask_gpt("movement neutral unverified",result)
