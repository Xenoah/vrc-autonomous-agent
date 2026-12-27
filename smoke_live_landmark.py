"""One real, local, unscaled landmark enrollment and two independent observations."""
from pathlib import Path
import time,json,numpy as np
from capture_wgc import collect
from sparse_world_map import SparseMap
def frame():
    f,_,_=collect(3,size=(320,240))
    return np.median(np.stack(f),axis=0).astype(np.float32)
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--world",required=True);p.add_argument("--landmark",required=True);p.add_argument("--private-solo",action="store_true");a=p.parse_args()
    if not a.private_solo:p.error("fresh private solo instance required")
    start=time.monotonic();m=SparseMap(a.world);m.add(a.landmark,frame())
    path=Path(__file__).parent/"training-runs"/"sparse-map-private.npz"
    if path.exists():raise FileExistsError("Existing local map preserved")
    m.save(path);m=SparseMap.load(path,a.world)
    results=[m.locate(frame()) for _ in range(2)]
    print(json.dumps({"world":a.world,"keyframes":len(m.frames),"descriptor_bytes":m.memory_bytes(),"storage_bytes":path.stat().st_size,"results":results,"elapsed_s":round(time.monotonic()-start,3),"raw_frames_saved":False,"position_metric":False}))
