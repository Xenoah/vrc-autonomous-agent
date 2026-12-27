"""Read-only, nonmetric sparse survey preview. No descriptors/images exported."""
from pathlib import Path
import json,base64,time,numpy as np
ROOT=Path(__file__).parent/"training-runs"
def map_paths(root=ROOT):
    paths=[]
    for pattern in ("sparse-map-private.npz","visual-survey-*.npz","continuous-survey-*.npz","route-survey-*.npz"):
        paths+=list(root.glob(pattern))
    return sorted(paths,key=lambda x:x.stat().st_mtime)[-30:]
def summarize(root=ROOT):
    maps=[]
    for survey_index,f in enumerate(map_paths(root)):
        try:
            with np.load(f,allow_pickle=False) as z:
                m=json.loads(str(z["meta"]));frames=m["frames"]
                if not 1<=len(frames)<=256:continue
                nodes=[];ids={}
                for i,fr in enumerate(frames):
                    name=fr["name"];ids[name]=i
                    d=z[f"d{i}"]
                    if d.ndim!=2 or d.shape[1]!=32 or d.shape[0]>160:raise ValueError("descriptor dimensions")
                    nodes.append({"id":i,"label":f"KF-{i:02d}","features":len(d),"metric":fr.get("position") is not None})
                edges=[{"from":ids[x[0]],"to":ids[x[1]],"type":"observed_view_transition"} for x in m["edges"] if x[0] in ids and x[1] in ids]
                maps.append({"survey_index":survey_index,"label":f"Survey {len(maps)+1}","kind":"landmark" if len(nodes)==1 else "visual survey","nodes":nodes,"edges":edges,"descriptor_bytes":sum(n["features"]*40 for n in nodes),"file_bytes":f.stat().st_size,"scaled":False})
        except (OSError,ValueError,KeyError,IndexError,TypeError):continue
    loops=[]
    try:
        for i,line in enumerate((root/"loop-results.jsonl").read_text(encoding="utf-8").splitlines()):
            x=json.loads(line)
            route=[r for r in x.get("route",[]) if r in ("forward","backward","left","right")]
            if len(route)>8:continue
            c=x.get("closure",{})
            loops.append({"label":f"Loop {i+1}","route":route,"attempts":x.get("attempts",0),"matched":x.get("matched",0),
                "duration_ms":x.get("duration_ms_per_step"),"steps_per_leg":x.get("steps_per_leg",1),"completed":x.get("completed",False),
                "closure_px":c.get("median_pixel_error"),"inliers":c.get("reference_inliers"),"visual_closure":c.get("visual_closure",False)})
    except (OSError,ValueError,TypeError):pass
    return {"maps":maps,"loops":loops[-20:],"metric_world_coordinates":False,"raw_images_exported":False,"descriptors_exported":False,"on_demand_features":True}

def feature_payload(survey,frame,root=ROOT):
    paths=map_paths(root)
    if type(survey)!=int or type(frame)!=int or not 0<=survey<len(paths) or not 0<=frame<256:raise ValueError("bad index")
    with np.load(paths[survey],allow_pickle=False) as z:
        m=json.loads(str(z["meta"]))
        if frame>=len(m["frames"]):raise ValueError("missing frame")
        p=np.ascontiguousarray(z[f"p{frame}"],dtype="<f4");d=np.ascontiguousarray(z[f"d{frame}"],dtype=np.uint8)
        if p.ndim!=2 or p.shape[1]!=2 or d.shape!=(len(p),32) or len(p)>160 or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1):raise ValueError("bad features")
        return {"survey":survey,"frame":frame,"count":len(p),"encoding":"little-endian float32 xy / uint8 ORB32 base64","points":base64.b64encode(p.tobytes()).decode("ascii"),"descriptors":base64.b64encode(d.tobytes()).decode("ascii"),"bytes":p.nbytes+d.nbytes,"raw_images":False}

def cloud_preview(root=ROOT):
    paths=sorted(root.glob("relative-cloud-*.json"),key=lambda p:p.stat().st_mtime)[-8:]
    clouds=[]
    for i,path in enumerate(paths):
        try:
            d=json.loads(path.read_text(encoding="utf-8"));p=np.array(d["points"],dtype=float)
            if not 1<=len(p)<=400 or p.shape!=(len(p),3) or not np.isfinite(p).all():continue
            r=np.array(d["pose"]["rotation_matrix"],dtype=float);t=np.array(d["pose"]["translation_unit"],dtype=float)
            if r.shape!=(3,3) or t.shape!=(3,) or not np.isfinite(r).all() or not np.isfinite(t).all():continue
            camera=-r.T@t
            cr=r.T; angles=[np.degrees(np.arctan2(cr[2,1],cr[2,2])),np.degrees(np.arctan2(-cr[2,0],np.hypot(cr[0,0],cr[1,0]))),np.degrees(np.arctan2(cr[1,0],cr[0,0]))]
            clouds.append({"label":f"Scan {i+1}","points":p.tolist(),"camera_translation_unit":np.round(camera,6).tolist(),"camera_axes_pitch_x_yaw_y_roll_z_deg":np.round(angles,3).tolist(),"count":len(p),"parallax_deg":d["median_parallax_deg"],"reprojection_px":d["median_reprojection_px"],"metric":False,"assumed_hfov_deg":d["intrinsics_assumed_hfov_deg"]})
        except (OSError,ValueError,KeyError,IndexError,TypeError):continue
    for i,path in enumerate(sorted(root.glob("merged-cloud-*.json"),key=lambda p:p.stat().st_mtime)[-4:]):
        try:
            if path.stat().st_size>1_000_000:continue
            d=json.loads(path.read_text(encoding="utf-8"));p=np.asarray(d["points"],dtype=float)
            if d.get("metric") is not False or d.get("scans",0)<2 or p.shape!=(len(p),3) or not 1<=len(p)<=1600 or not np.isfinite(p).all():continue
            clouds.append({"label":f"Atlas {i+1} (relative)","points":p.tolist(),"count":len(p),"is_atlas":True,"scans":d["scans"],"registered_links":d["registered_links"],"metric":False})
        except (OSError,ValueError,KeyError,TypeError):continue
    return {"clouds":clouds,"raw_images":False,"scale":"relative scan baseline or registered atlas anchor; never metres"}


def vision_preview(root=ROOT,now=None):
    """Only recent bounded numeric observer data; never raw frames."""
    offline={"active":False,"state":"OFFLINE","points":[],"pose":None,"metric":False}
    try:
        now=time.time() if now is None else now
        p=root/"vision-status.json"
        if p.stat().st_size>65536:return offline
        d=json.loads(p.read_text(encoding="utf-8"))
        age=now-float(d["updated"])
        if not 0<=age<=2.0 or d.get("captured_window_only") is not True:return offline
        points=np.asarray(d["points"],dtype=float).reshape(-1,2)
        if len(points)>100 or not np.isfinite(points).all() or np.any(points<0) or np.any(points>1):return offline
        flow=d.get("flow_px")
        if flow is not None:
            flow=np.asarray(flow,dtype=float)
            if flow.shape!=(2,) or not np.isfinite(flow).all():return offline
            flow=flow.tolist()
        pose=None
        if d.get("pose"):
            q=d["pose"];t=np.asarray(q["translation_unit"],dtype=float);r=np.asarray(q["rotation_matrix"],dtype=float)
            if t.shape==(3,) and r.shape==(3,3) and np.isfinite(t).all() and np.isfinite(r).all() and abs(np.linalg.norm(t)-1)<.02:
                angles=[np.degrees(np.arctan2(r[2,1],r[2,2])),np.degrees(np.arctan2(-r[2,0],np.hypot(r[0,0],r[1,0]))),np.degrees(np.arctan2(r[1,0],r[0,0]))]
                pose={"translation_unit":t.tolist(),"rotation_deg":np.round(angles,3).tolist(),"metric":False}
        ms=float(d["processing_ms"]);hz=float(d["sample_fps"]);actual=float(d.get("actual_fps",hz))
        if not np.isfinite([ms,hz,actual]).all() or not 0<=ms<=10000 or not 0<=hz<=30 or not 0<=actual<=60:return offline
        return {"active":True,"state":str(d["state"])[:24],"points":points.tolist(),"count":len(points),"flow_px":flow,"track_inliers":max(0,min(10000,int(d["track_inliers"]))),"processing_ms":ms,"sample_fps":hz,"actual_fps":actual,"age_ms":round(age*1000),"pose":pose,"metric":False}
    except (OSError,ValueError,KeyError,TypeError,OverflowError):return offline
