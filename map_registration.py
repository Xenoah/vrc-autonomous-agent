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

def register_coarse_relative(source,target,seed=2026):
    """Approximate relative triangulation can have depth-dependent noise.
    Bounded 5% median depth tolerance, independently held-out points. Never metric.
    """
    a=np.asarray(source,dtype=float);b=np.asarray(target,dtype=float)
    if a.shape!=b.shape or a.ndim!=2 or a.shape[1]!=3 or len(a)<40 or not np.isfinite(a).all() or not np.isfinite(b).all():raise ValueError("need >=40 common 3D points")
    depth=float(np.median(np.abs(b[:,2])))
    threshold=max(.12,min(.6,.05*depth))
    if threshold<=.12:raise ValueError("no coarse relaxation on shallow cloud")
    rng=np.random.default_rng(seed);idx=rng.permutation(len(a));n=max(10,len(a)//4);test=idx[:n];train=idx[n:]
    q=register(a[train],b[train],threshold=threshold,trials=500,seed=seed)
    s=q["scale"];R=np.asarray(q["rotation"]);t=np.asarray(q["translation"])
    e=np.linalg.norm(s*(a@R.T)+t-b,axis=1)
    ok=e<threshold;hold=ok[test]
    if int(hold.sum())<8 or float(hold.mean())<.65 or float(np.median(e[test]))>threshold*.7 or ok.mean()<.65:raise ValueError("coarse registration independent holdout failed")
    # Validate inliers are not a single planar/linear clump; 3D dispersion must have >=2 axes.
    if np.linalg.matrix_rank(a[ok]-a[ok].mean(0))<2:raise ValueError("coarse registration degenerate")
    return {"scale":s,"rotation":R.tolist(),"translation":t.tolist(),"inliers":int(ok.sum()),"ratio":float(ok.mean()),"median_error":float(np.median(e[ok])),"metric":False,"coarse_relative":True,"threshold_unit":threshold,"holdout_count":len(test),"holdout_inliers":int(hold.sum()),"holdout_median_error":float(np.median(e[test]))}
