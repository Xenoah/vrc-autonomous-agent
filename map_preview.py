"""Read-only, nonmetric sparse survey preview. No descriptors/images exported."""
from pathlib import Path
import json,numpy as np
ROOT=Path(__file__).parent/"training-runs"
def summarize(root=ROOT):
    maps=[]
    paths=[]
    for pattern in ("sparse-map-private.npz","visual-survey-*.npz","continuous-survey-*.npz"):
        paths+=list(root.glob(pattern))
    for f in sorted(paths,key=lambda x:x.stat().st_mtime)[-30:]:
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
                maps.append({"label":f"Survey {len(maps)+1}","kind":"landmark" if len(nodes)==1 else "visual survey","nodes":nodes,"edges":edges,"descriptor_bytes":sum(n["features"]*40 for n in nodes),"file_bytes":f.stat().st_size,"scaled":False})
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
    return {"maps":maps,"loops":loops[-20:],"metric_world_coordinates":False,"raw_images_exported":False,"descriptors_exported":False}
