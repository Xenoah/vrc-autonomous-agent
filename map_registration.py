"""Relative scale/rotation/translation registration of sparse measured 3D frames.
No map merge without common 3D feature correspondences and RANSAC support.
"""
import numpy as np
def sim3(source,target):
    a=np.asarray(source,dtype=float);b=np.asarray(target,dtype=float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<3 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("bad correspondence")
    ac=a-a.mean(0);bc=b-b.mean(0)
    if np.linalg.matrix_rank(ac)<2 or np.linalg.matrix_rank(bc)<2:raise ValueError("degenerate correspondences")
    U,S,Vt=np.linalg.svd(bc.T@ac/len(a))
    D=np.eye(3);D[-1,-1]=np.linalg.det(U@Vt)
    R=U@D@Vt
    scale=float((S*np.diag(D)).sum()/np.mean(np.sum(ac*ac,axis=1)))
    if not .05<=scale<=20:raise ValueError("bad relative scale")
    t=b.mean(0)-scale*R@a.mean(0)
    return scale,R,t
def register(source,target,threshold=.10,trials=200,seed=2026):
    a=np.asarray(source,dtype=float);b=np.asarray(target,dtype=float)
    if len(a)<12 or a.shape!=b.shape:raise ValueError("need common 3D landmarks")
    rng=np.random.default_rng(seed);best=None
    for _ in range(trials):
        idx=rng.choice(len(a),3,replace=False)
        try:s,r,t=sim3(a[idx],b[idx])
        except ValueError:continue
        err=np.linalg.norm((s*(a@r.T)+t)-b,axis=1);ok=err<threshold
        if best is None or ok.sum()>best.sum():best=ok
    if best is None or best.sum()<12 or best.mean()<.6:raise ValueError("registration insufficient")
    s,r,t=sim3(a[best],b[best]);e=np.linalg.norm(s*(a@r.T)+t-b,axis=1);ok=e<threshold
    if ok.sum()<12 or ok.mean()<.6:raise ValueError("registration verify failed")
    return {"scale":s,"rotation":r.tolist(),"translation":t.tolist(),"inliers":int(ok.sum()),"ratio":float(ok.mean()),"median_error":float(np.median(e[ok])),"metric":False}
