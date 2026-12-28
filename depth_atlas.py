"""Calibrated multiview depth -> conservative visible mesh + stable local marker IDs.
No game process access or inferred distance from movement commands. Unknown stays unknown.
All poses are camera-to-atlas transforms provided by an independently validated tracker.
"""
from dataclasses import dataclass
import math,time,json
import numpy as np
from stereo_depth import Calibration

@dataclass(frozen=True)
class View:
    depth:np.ndarray
    rotation:np.ndarray
    translation:np.ndarray
    stamp:float
    epoch:str
    pose_verified:bool=False
    def validate(self,c):
        r=np.asarray(self.rotation);t=np.asarray(self.translation)
        if (self.pose_verified is not True or not self.epoch or not math.isfinite(self.stamp)
            or self.depth.shape!=(c.height,c.width) or self.depth.dtype not in (np.float32,np.float64)
            or np.isinf(self.depth).any() or r.shape!=(3,3) or t.shape!=(3,)
            or not np.isfinite(r).all() or not np.isfinite(t).all()
            or not np.allclose(r.T@r,np.eye(3),atol=1e-4) or abs(np.linalg.det(r)-1)>1e-4):
            raise ValueError("independently verified calibrated view required")
        finite=np.isfinite(self.depth)
        if np.any((self.depth[finite]<.15)|(self.depth[finite]>20)):raise ValueError("depth out of range")

def backproject(c,d):
    y,x=np.indices(d.shape)
    return np.stack(((x-c.cx)*d/c.fx,(y-c.cy)*d/c.fy,d),axis=-1)

def optimized_quads(valid_cells,xyz,gy,gx,stride):
    """Greedy aligned 4x4/2x2 cell joining, only with all interior points
    confirmed and close to one plane. Different depths/holes remain separate.
    Retain fine triangles for ray queries; quads serve the lightweight renderer.
    """
    available=valid_cells.copy();rows,cols=available.shape;quads=[];spans=[]
    nw=len(gx)
    for size in (4,2,1):
        for y in range(0,rows-size+1,size):
            for x in range(0,cols-size+1,size):
                if not available[y:y+size,x:x+size].all():continue
                if size>1:
                    patch=xyz[gy[y]:gy[y+size]+1,gx[x]:gx[x+size]+1]
                    a=patch[0,0];b=patch[0,-1];d=patch[-1,0]
                    normal=np.cross(b-a,d-a);norm=np.linalg.norm(normal)
                    if norm<1e-9:continue
                    residual=np.abs((patch-a)@(normal/norm))
                    if not np.isfinite(residual).all() or residual.max()>.015:continue
                available[y:y+size,x:x+size]=False
                tl=y*nw+x;quads.append([tl,tl+size,tl+size*nw+size,tl+size*nw]);spans.append(size)
    return np.asarray(quads,dtype=int).reshape(-1,4),np.asarray(spans,dtype=np.int16)

def visible_mesh(c,views,stride=4):
    """One reference view, 1-5 additional viewpoints. Full-resolution cross-check.
    Each triangle comes from a connected reference pixel patch independently
    confirmed in a translated view. No bridging missing depths or discontinuities.
    """
    if not c.valid() or not 2<=len(views)<=6 or type(stride)!=int or not 2<=stride<=16:
        raise ValueError("bounded calibrated scan required")
    for v in views:v.validate(c)
    ref=views[0]
    if len({v.stamp for v in views})!=len(views) or any(v.epoch!=ref.epoch for v in views):
        raise ValueError("duplicate or cross-world views")
    d=ref.depth;h,w=d.shape;local=backproject(c,d)
    xyz=local@ref.rotation.T+ref.translation
    yy,xx=np.where(np.isfinite(d));pts=xyz[yy,xx]
    supports=np.zeros(d.shape,np.uint8);supports[yy,xx]=1
    conflicts=np.zeros(d.shape,bool)
    independent=0
    for v in views[1:]:
        if np.linalg.norm(v.translation-ref.translation)<.015:continue
        independent+=1
        p=(pts-v.translation)@v.rotation
        good=np.isfinite(p).all(1)&(p[:,2]>=.15)&(p[:,2]<=20)
        indices=np.flatnonzero(good);q=p[indices]
        u=np.rint(c.fx*q[:,0]/q[:,2]+c.cx).astype(int)
        vv=np.rint(c.fy*q[:,1]/q[:,2]+c.cy).astype(int)
        inside=(u>=0)&(u<w)&(vv>=0)&(vv<h)
        indices=indices[inside];q=q[inside];u=u[inside];vv=vv[inside]
        measured=v.depth[vv,u];tol=.035+.025*q[:,2]
        valid=np.isfinite(measured)
        agree=valid&(np.abs(measured-q[:,2])<=tol)
        # Closer surface may occlude the anchor. Clearly farther surface is a
        # free-space contradiction; never promote the anchor in that direction.
        disagree=valid&(measured>q[:,2]+tol)
        supports[yy[indices[agree]],xx[indices[agree]]]+=1
        conflicts[yy[indices[disagree]],xx[indices[disagree]]]=True
    confirmed=(supports>=2)&~conflicts
    gy=np.arange(0,h,stride);gx=np.arange(0,w,stride)
    iy,ix=np.meshgrid(gy[:-1],gx[:-1],indexing="ij")
    valid_cells=np.ones(iy.shape,bool)
    lo=np.full(iy.shape,np.inf);hi=np.full(iy.shape,-np.inf)
    # Check all pixels in the cell, not just the corners. Avoid bridging narrow holes.
    for dy in range(stride+1):
        for dx in range(stride+1):
            z=d[iy+dy,ix+dx];valid_cells&=confirmed[iy+dy,ix+dx]
            lo=np.minimum(lo,z);hi=np.maximum(hi,z)
    valid_cells &= (hi-lo)<=.045+.06*lo
    j,i=np.where(valid_cells)
    nw=len(gx);tl=j*nw+i
    faces=np.stack((np.stack((tl,tl+nw,tl+1),1),
                    np.stack((tl+1,tl+nw,tl+nw+1),1)),1).reshape(-1,3)
    flat=xyz[np.ix_(gy,gx)].reshape(-1,3)
    quads,spans=optimized_quads(valid_cells,xyz,gy,gx,stride)
    used=np.unique(faces);mapping=np.full(len(flat),-1,int);mapping[used]=np.arange(len(used))
    faces=mapping[faces];quads=mapping[quads];vertices=flat[used].astype(np.float32)
    return {"state":"CONFIRMED_PARTIAL" if len(faces) else "UNKNOWN",
            "vertices":vertices,"faces":faces,"quads":quads,"quad_spans":spans,"confirmed":confirmed,
            "depth":d,"support":supports,"views":independent+1,
            "coverage":float(confirmed.mean()),"metric":True,
            "reason":"visible verified support only" if len(faces) else "insufficient independent geometry"}

class MarkerAtlas:
    """Places virtual landmark markers on verified surface points, not in VRChat.
    Persistent IDs survive jitter and temporary absence within the same atlas epoch.
    They are geometric aliases, not a proof of semantic object identity.
    """
    def __init__(self,epoch,spacing=.40,match=.16):
        if not epoch or not 0<match<spacing/2 or not math.isfinite(spacing):raise ValueError("invalid atlas")
        self.epoch=epoch;self.spacing=spacing;self.match=match;self.next=1;self.records={}
    def update(self,mesh,epoch):
        if epoch!=self.epoch:raise ValueError("cross-world marker update forbidden")
        xyz=np.asarray(mesh["vertices"])
        if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():raise ValueError("bad mesh vertices")
        if not len(xyz):return []
        cells=np.floor(xyz/self.spacing).astype(int)
        keys=np.unique(cells,axis=0)
        occupied=set();used_vertices=set();shown=[]
        # Existing IDs get priority when a nearby independently confirmed vertex remains.
        for k,q in self.records.items():
            distances=np.sum((xyz-q)**2,axis=1)
            if used_vertices:distances[list(used_vertices)]=np.inf
            nearest=int(np.argmin(distances))
            if float(distances[nearest])>=self.match**2:continue
            cell=tuple(cells[nearest])
            used_vertices.add(nearest)
            occupied.add(cell);shown.append({"id":k,"position":q.round(4).tolist()})
            if len(shown)>=96:return shown
        for cell in keys:
            key=tuple(cell)
            if key in occupied:continue
            candidates=xyz[np.all(cells==cell,axis=1)]
            center=(cell+.5)*self.spacing
            p=candidates[int(np.argmin(np.sum((candidates-center)**2,axis=1)))]
            if any(np.linalg.norm(p-q)<self.match for q in self.records.values()):continue
            if len(self.records)>=512:break
            k=f"M{self.next:05d}";self.next+=1;self.records[k]=p.copy()
            occupied.add(key);shown.append({"id":k,"position":p.round(4).tolist()})
            if len(shown)>=96:break
        return shown
    def checkpoint(self):
        return {"epoch":self.epoch,"spacing":self.spacing,"match":self.match,"next":self.next,
                "records":{k:v.tolist() for k,v in self.records.items()}}
    @classmethod
    def restore(cls,obj,epoch):
        if obj.get("epoch")!=epoch:raise ValueError("different atlas epoch")
        a=cls(epoch,obj["spacing"],obj["match"])
        records=obj["records"];n=obj["next"]
        if type(n)!=int or not 1<=n<=513 or len(records)!=n-1:raise ValueError("invalid marker serial")
        if set(records)!={f"M{i:05d}" for i in range(1,n)}:raise ValueError("invalid marker ids")
        for k,v in records.items():
            x=np.asarray(v,dtype=float)
            if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError("invalid marker")
            a.records[k]=x
        a.next=n;return a

def demo_views(seed=0,w=320,h=240):
    """Synthetic two-plane camera depth (metric ground truth, not VRChat)."""
    c=Calibration(300.,300.,w/2,h/2,.064,w,h,True)
    # Two separated surfaces: nearer left half at z=1.7, farther right at z=3.
    # Render their intersection from each camera position; central border occludes.
    def render(tx,stamp):
        _,x=np.indices((h,w));nearx=tx+(x-c.cx)*1.7/c.fx
        z=np.where(nearx<0,1.7,3.).astype(np.float32)
        # Deterministic small independent depth noise and holes.
        rng=np.random.default_rng(seed+stamp)
        z+=rng.normal(0,.002,z.shape).astype(np.float32)
        z[rng.random(z.shape)<.001]=np.nan
        return View(z,np.eye(3),np.array([tx,0.,0.]),float(stamp),"synthetic",True)
    return c,[render(0.,1),render(.064,2),render(-.064,3)]

def preview_payload(mesh,markers,source,c=None,ref=None):
    d=mesh["depth"];s=mesh["support"];ok=mesh["confirmed"]
    # Downsample depth display only; no raw RGB frames.
    z=d[::4,::4];v=ok[::4,::4]
    depth=np.where(np.isfinite(z)&v,z,-1).round(3).tolist()
    return {"source":source,"state":mesh["state"],"coverage":round(mesh["coverage"],4),
        "metric":mesh["metric"],"views":mesh["views"],"vertices":mesh["vertices"].round(4).tolist(),
        "faces":mesh["faces"].tolist(),"quads":mesh["quads"].tolist(),"markers":markers,"depth":depth,"depth_unknown":-1,
        "camera": {"width":c.width,"height":c.height,"fx":c.fx,"fy":c.fy,"cx":c.cx,"cy":c.cy,"rotation":ref.rotation.tolist(),"translation":ref.translation.tolist()} if c is not None and ref is not None else None}

def main():
    import argparse
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument("--demo",action="store_true",required=True);p.add_argument("--save",action="store_true")
    a=p.parse_args();atlas=MarkerAtlas("synthetic");times=[];cover=[];counts=[];quad_counts=[];ids=[]
    for seed in range(100):
        c,views=demo_views(seed);t=time.perf_counter();m=visible_mesh(c,views)
        markers=atlas.update(m,"synthetic");times.append((time.perf_counter()-t)*1000)
        cover.append(m["coverage"]);counts.append(len(m["faces"]));quad_counts.append(len(m["quads"]));ids.append({x["id"] for x in markers})
    intersections=[len(ids[0]&x)/max(1,len(ids[0])) for x in ids[1:]]
    out=preview_payload(m,markers,"synthetic_calibrated_depth_demo",c,views[0])
    if a.save:
        p=Path(__file__).parent/"training-runs"/"mesh-preview.json";p.parent.mkdir(exist_ok=True)
        tmp=p.with_suffix(".tmp");tmp.write_text(json.dumps(out,allow_nan=False,separators=(",",":")),encoding="utf-8");tmp.replace(p)
        from depth_archive import archive
        archive(p.with_name("mesh-depth-demo.npz"),c,views,atlas)
    print(json.dumps({"source":out["source"],"trials":len(times),"median_ms":round(float(np.median(times)),2),
        "p95_ms":round(float(np.percentile(times,95)),2),"min_coverage":round(min(cover),4),
        "min_faces":min(counts),"max_quads":max(quad_counts),"last_quads":len(m["quads"]),"marker_ids":len(markers),"min_marker_retention":round(min(intersections),3),
        "input_sent":False,"real_vrchat":False}))
if __name__=="__main__":main()
