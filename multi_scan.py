"""Two measured private baselines, cross-checked relative registration and return.
No input until fresh owner/teacher admission; first uncertain motion stops.
"""
import argparse,json,time,uuid,ctypes,hashlib
from pathlib import Path
import numpy as np,cv2
from agent_supervisor import Admission,Lease,STOP,RUNS
from live_replay import window,listener_matches,append
from continuous_motion import pulse
from scan_3d import shot,correspond,reconstruct
from vision_motion import match_background
from relative_cloud_atlas import RelativeCloudAtlas
from ui_role import current
def reconstruct_pair(a,b,world):
    if a.shape!=b.shape:raise ValueError("viewport changed")
    h,w=a.shape;K=np.array([[w/2,0,w/2],[0,w/2,h/2],[0,0,1.]],np.float64)
    x,y,d=correspond(a,b,True);r=reconstruct(x,y,K,d)
    r.update({"world_key":world,"scan_id":uuid.uuid4().hex,"source":"actual_vrchat_wgc","scale":"relative unit baseline; approximate FOV","intrinsics_assumed_hfov_deg":90,"metric":False,"raw_images_saved":False})
    return r
def run(world,admission):
    if not admission.allowed() or STOP.exists():raise RuntimeError("fresh private owner admission required")
    with Lease():
        hwnd,pid=window()
        def admit():
            try:return bool(not STOP.exists() and window()==(hwnd,pid) and ctypes.windll.user32.GetForegroundWindow()==hwnd)
            except Exception:return False
        if not admit() or not listener_matches(pid) or current(world)!="gameplay":raise RuntimeError("game preflight failed")
        origin=shot();before=origin;scans=[];results=[];atlas=RelativeCloudAtlas(world)
        for direction in ("right","left"):
            if not admit() or current(world)!="gameplay" or not listener_matches(pid):break
            motion,_,perf=pulse(direction,kind="move",duration=.15,admit=admit)
            pred="move_"+direction+"_visual"
            ok=motion.get("actual")==pred and motion.get("stop") is True and motion.get("tracking_coverage",0)>=.85 and motion.get("max_missing_pairs",999)<=3
            row={"source":"tool_live","observer":"multi_scan","id":uuid.uuid4().hex,"action":"osc_move_"+direction,"before":"gameplay","predicted":pred,"actual":motion.get("actual","unknown"),"grade":"matched" if ok else "unverified","input_sent":True,"capture_before_after":True,"live_motion":True,"metric_position":False,"scores":motion,"performance":perf,"record":"observer_verdict"}
            append(row);results.append({"direction":direction,"grade":row["grade"],"stop":motion.get("stop")})
            if not ok:break
            after=shot()
            try:
                r=reconstruct_pair(before,after,world)
                path=RUNS/("relative-cloud-"+r["scan_id"][:8]+".json")
                path.write_text(json.dumps(r),encoding="utf-8");s=atlas.add(r)
                scans.append({"point_count":r["point_count"],"parallax_deg":r["median_parallax_deg"],"reprojection_px":r["median_reprojection_px"],"registration":s["state"],"inliers":s.get("inliers",0)})
            except (ValueError,cv2.error) as e:scans.append({"state":"unverified","reason":str(e)[:140]})
            before=after
        closure={}
        if len(results)==2 and all(x["grade"]=="matched" for x in results):
            small=lambda a:cv2.resize(a,(320,240))
            match=match_background(small(origin),small(before))
            if match is not None:
                x,y,ratio=match;error=float(np.median(np.linalg.norm(x-y,axis=1)))
                closure={"median_pixel_error":round(error,3),"inliers":len(x),"visual_closure":error<=3 and len(x)>=40 and ratio>=.75}
        d=atlas.preview()
        if d["scans"]>=2:
            path=RUNS/("merged-cloud-"+hashlib.sha256(world.encode()).hexdigest()[:12]+".json");tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(d),encoding="utf-8");tmp.replace(path)
        return {"attempts":len(results),"verified_motion":sum(x["grade"]=="matched" for x in results),"scans":scans,"atlas_scans":d["scans"],"atlas_points":d["point_count"],"closure":closure,"metric":False,"raw_images_saved":False}
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--world",required=True)
    for k in ("muse-released","private-solo","owner-present","gameplay-visible","clear-floor","manual-stop-ready"):p.add_argument("--"+k,action="store_true")
    a=p.parse_args();print(json.dumps(run(a.world,Admission(a.muse_released,a.private_solo,a.owner_present,a.gameplay_visible,a.clear_floor,a.manual_stop_ready))))
