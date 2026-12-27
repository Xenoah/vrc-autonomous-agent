"""Same-world, bounded relative 3D atlas with independently validated registration."""
import numpy as np
from merge_3d import merge
class RelativeCloudAtlas:
    def __init__(self,world_key,max_scans=16):
        if not world_key or not 2<=max_scans<=32:raise ValueError("world and bounded size required")
        self.world=world_key;self.max_scans=max_scans;self.scans={};self.transforms={};self.links={}
    def _validate(self,scan):
        if scan.get("world_key")!=self.world or scan.get("metric") is not False:raise ValueError("world/scale mismatch")
        key=scan.get("scan_id")
        if not isinstance(key,str) or not key or len(key)>64 or key in self.scans:raise ValueError("unknown or duplicate scan")
        p=np.asarray(scan["points"],dtype=float);d=np.asarray(scan["point_descriptors"])
        if p.ndim!=2 or p.shape[1]!=3 or not 16<=len(p)<=400 or not np.isfinite(p).all() or d.shape!=(len(p),32) or d.dtype.kind not in "ui" or np.any(d<0) or np.any(d>255):raise ValueError("invalid cloud")
        return key,p
    def add(self,scan):
        key,p=self._validate(scan)
        if len(self.scans)>=self.max_scans:raise ValueError("scan limit")
        if not self.scans:
            self.scans[key]=scan;self.transforms[key]=(1.,np.eye(3),np.zeros(3));return {"state":"anchor","metric":False}
        options=[]
        for k,prior in self.scans.items():
            try:r=merge(prior,scan)["registration"]
            except (ValueError,KeyError):continue
            s,R,t=self.transforms[k]
            ss=s*r["scale"];RR=R@np.asarray(r["rotation"]);tt=s*R@np.asarray(r["translation"])+t
            if not .01<=ss<=100:continue
            options.append((r["inliers"],-r["median_error"],k,ss,RR,tt,r))
        if not options:return {"state":"unregistered","reason":"no verified overlap","metric":False}
        options.sort(key=lambda x:(x[0],x[1]),reverse=True)
        n,e,k,s,R,t,r=options[0]
        a=s*(p@R.T)+t
        for _,_,j,ss,RR,tt,q in options[1:]:
            b=ss*(p@RR.T)+tt
            if float(np.median(np.linalg.norm(a-b,axis=1)))>.25:return {"state":"conflict","reason":"independent registrations disagree","metric":False}
        self.scans[key]=scan;self.transforms[key]=(s,R,t);self.links[key]={"anchor":k,"inliers":n,"median_error":r["median_error"],"independent_support":len(options),"coarse_relative":bool(r.get("coarse_relative")),"holdout_inliers":r.get("holdout_inliers"),"holdout_count":r.get("holdout_count")}
        return {"state":"registered","inliers":n,"independent_support":len(options),"coarse_relative":bool(r.get("coarse_relative")),"holdout_inliers":r.get("holdout_inliers"),"holdout_count":r.get("holdout_count"),"metric":False}
    def preview(self,max_points=1600):
        if not 32<=max_points<=4000:raise ValueError("point cap")
        points=[]
        for k,scan in self.scans.items():
            s,R,t=self.transforms[k];p=np.asarray(scan["points"],dtype=float);points.append(s*(p@R.T)+t)
        p=np.vstack(points) if points else np.empty((0,3))
        if len(p):
            # Voxel deduplication at 0.03 anchor units, deterministic cap.
            _,idx=np.unique(np.round(p/.03).astype(np.int64),axis=0,return_index=True);p=p[np.sort(idx)]
            if len(p)>max_points:p=p[np.linspace(0,len(p)-1,max_points,dtype=int)]
        return {"points":p.round(4).tolist(),"point_count":len(p),"scans":len(self.scans),"registered_links":len(self.links),"coarse_links":sum(x.get("coarse_relative",False) for x in self.links.values()),"metric":False,"scale":"anchor relative baseline; not metres","motion_allowed":False}

def load_local(world_key,root):
    import json
    from pathlib import Path
    root=Path(root)
    a=RelativeCloudAtlas(world_key);results=[]
    for path in sorted(root.glob("relative-cloud-*.json"),key=lambda p:p.stat().st_mtime)[-32:]:
        try:
            if path.stat().st_size>3_000_000:continue
            scan=json.loads(path.read_text(encoding="utf-8"))
            if scan.get("world_key")!=world_key or scan.get("source")!="actual_vrchat_wgc":continue
            results.append(a.add(scan))
        except (ValueError,KeyError,TypeError,OSError):continue
    return a,results
if __name__=="__main__":
    import argparse,json,hashlib
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("--world",required=True);p.add_argument("--save",action="store_true");args=p.parse_args()
    root=Path(__file__).parent/"training-runs";a,results=load_local(args.world,root);d=a.preview()
    if args.save and d["scans"]>=2:
        path=root/("merged-cloud-"+hashlib.sha256(args.world.encode()).hexdigest()[:12]+".json")
        tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(d),encoding="utf-8");tmp.replace(path)
    print(json.dumps({k:v for k,v in d.items() if k!="points"}|{"registration_states":[r["state"] for r in results]}))
