import argparse,json,time,uuid
from continuous_motion import pulse
from live_replay import append
from live_curriculum import ask_gpt
if __name__=="__main__":
    p=argparse.ArgumentParser()
    for k in ("private-solo","owner-present","gameplay-visible","floor-clear","manual-stop-ready"):p.add_argument("--"+k,action="store_true")
    a=p.parse_args()
    if not(a.private_solo and a.owner_present and a.gameplay_visible and a.floor_clear and a.manual_stop_ready):p.error("fresh supervised clear floor required")
    r,_,perf=pulse("right",kind="compound",duration=.10)
    ok=r.get("compound_tracking_ok",False)
    d={"source":"tool_live","observer":"wgc_compound_calibration","id":uuid.uuid4().hex,"action":"osc_run_forward_jump_look_right","predicted":"compound_tracked_and_stopped","actual":"compound_tracked_and_stopped" if ok else "unknown","grade":"matched" if ok else "unverified","input_sent":True,"capture_before_after":True,"live_motion":True,"metric_position":False,"scores":r,"performance":perf,"record":"observer_verdict"}
    append(d);print(json.dumps(d))
    if not ok:ask_gpt("compound tracking or neutral unverified",r)
