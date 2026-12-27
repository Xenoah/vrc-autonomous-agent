"""Supervised real camera-turn relocalization, never translates player."""
import argparse,json,socket,time,uuid
from pathlib import Path
from smoke_live_landmark import frame
from sparse_world_map import SparseMap
from vision_motion import flow
from live_replay import window,listener_matches,digital_look_once,append
from live_curriculum import ask_gpt
def main():
    p=argparse.ArgumentParser()
    p.add_argument("--private-solo",action="store_true");p.add_argument("--owner-present",action="store_true")
    a=p.parse_args()
    if not(a.private_solo and a.owner_present):p.error("fresh owner-supervised private session required")
    m=SparseMap.load(Path(__file__).parent/"training-runs"/"sparse-map-private.npz","VRChat Home - private rehearsal")
    base=frame();again=frame()
    if m.locate(base)["state"]!="landmark_match" or flow(base,again)["direction"]!="stationary":raise RuntimeError("baseline not verified")
    out=[];start=time.monotonic()
    for direction in ("left","right"):
        hwnd,pid=window()
        if not listener_matches(pid):raise RuntimeError("OSC unavailable")
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:digital_look_once(lambda p:sock.sendto(p,("127.0.0.1",9000)),direction)
        new=frame();still=frame()
        motion=flow(again,new);stop=flow(new,still);place=m.locate(new)
        success=motion["direction"]=="look_"+direction and stop["direction"]=="stationary" and place["state"]=="landmark_match"
        r={"source":"tool_live","observer":"wgc_feature_relocalization","id":uuid.uuid4().hex,"action":"map_look_"+direction,"before":"landmark_match","predicted":"landmark_match","actual":place["state"],"grade":"matched" if success else "unverified","input_sent":True,"capture_before_after":True,"live_motion":False,"view_rotation":True,"scores":motion,"stop":stop,"landmark_inliers":place.get("inliers",0),"metric_position":False,"record":"observer_verdict"}
        append(r);out.append(r)
        if not success:
            ask_gpt("map relocalization or rotation unverified",{"motion":motion,"stop":stop,"landmark":place["state"]});break
        again=still
    print(json.dumps({"attempts":len(out),"matched":sum(x["grade"]=="matched" for x in out),"elapsed_s":round(time.monotonic()-start,3),"results":[{k:x[k] for k in ("action","grade","landmark_inliers","scores","stop")} for x in out]}))
if __name__=="__main__":main()
