"""Shared-anchor multiview reconstruction. One relative anchor, heldout reprojection test.
No absolute spatial scale; only real measured 2D feature observations are used.
"""
import numpy as np,cv2,math
from scan_3d import reconstruct
def extract(image):
    h,w=image.shape;mask=np.full((h,w),255,np.uint8)
    mask[:int(h*.12)]=0;mask[-int(h*.06):]=0;mask[:int(h*.36),int(w*.68):]=0
    orb=cv2.ORB_create(nfeatures=550,edgeThreshold=15,patchSize=25,fastThreshold=12)
    k,d=orb.detectAndCompute(np.uint8(np.clip(image*255,0,255)),mask)
    if d is None or len(k)<30:raise ValueError("anchor features insufficient")
    return np.float32([x.pt for x in k]),d
def match_anchor(anchor,view):
    p,d=anchor;q,e=extract(view);bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    f={m[0].queryIdx:m[0].trainIdx for m in bf.knnMatch(d,e,k=2) if len(m)==2 and m[0].distance<.76*m[1].distance}
    b={m[0].queryIdx:m[0].trainIdx for m in bf.knnMatch(e,d,k=2) if len(m)==2 and m[0].distance<.76*m[1].distance}
    pairs=[(i,j) for i,j in f.items() if b.get(j)==i]
    if len(pairs)<30:raise ValueError("baseline correspondences insufficient")
    ids=np.array([i for i,j in pairs]);js=np.array([j for i,j in pairs])
    return p[ids],q[js],d[ids],ids
def baseline(anchor,view,K):
    x,y,d,ids=match_anchor(anchor,view)
    return reconstruct(x,y,K,d,ids)
def unpack(r):
    ids=r["anchor_ids"];pts=np.asarray(r["points"],dtype=float);uv0=np.asarray(r["uv_anchor"],dtype=float);uv1=np.asarray(r["uv_view"],dtype=float)
    if len(ids)!=len(pts) or len(set(ids))!=len(ids) or pts.shape!=(len(ids),3) or uv0.shape!=(len(ids),2) or uv1.shape!=(len(ids),2) or not np.isfinite(pts).all():raise ValueError("bad measured observations")
    return {int(i):(p,a,b) for i,p,a,b in zip(ids,pts,uv0,uv1)},np.asarray(r["pose"]["rotation_matrix"],dtype=float),np.asarray(r["pose"]["translation_unit"],dtype=float)
def project(P,pts):
    q=np.c_[pts,np.ones(len(pts))]@P.T
    return q[:,:2]/np.maximum(q[:,2:3],1e-8),q[:,2]
def triangulate(obs,projections):
    A=[]
    for (u,v),P in zip(obs,projections):A.extend((u*P[2]-P[0],v*P[2]-P[1]))
    _,_,V=np.linalg.svd(np.asarray(A));p=V[-1]
    if abs(p[3])<1e-10:raise ValueError("infinite point")
    return p[:3]/p[3]
def merge_shared(first,second,K,seed=2026):
    A,R1,t1=unpack(first);B,R2,t2=unpack(second);ids=sorted(set(A)&set(B))
    if len(ids)<30:raise ValueError("shared anchor observations insufficient")
    x=np.array([A[i][0] for i in ids]);y=np.array([B[i][0] for i in ids])
    u0=np.array([A[i][1] for i in ids]);u0b=np.array([B[i][1] for i in ids])
    u1=np.array([A[i][2] for i in ids]);u2=np.array([B[i][2] for i in ids])
    if np.max(np.linalg.norm(u0-u0b,axis=1))>.1:raise ValueError("anchor pixel identity mismatch")
    if np.any(x[:,2]<=0) or np.any(y[:,2]<=0):raise ValueError("invalid anchor depth")
    P0=K@np.c_[np.eye(3),np.zeros(3)];P1=K@np.c_[R1,t1]
    rng=np.random.default_rng(seed);idx=rng.permutation(len(ids));hold=idx[:max(10,len(ids)//4)];train=idx[max(10,len(ids)//4):]
    ratios=x[:,2]/y[:,2];initial=float(np.exp(np.median(np.log(ratios[train]))))
    if not .05<=initial<=20:raise ValueError("relative scale invalid")
    def errors(s):
        P2=K@np.c_[R2,s*t2]
        b,z1=project(P1,s*y);c,z2=project(P2,x)
        er=np.maximum(np.linalg.norm(b-u1,axis=1),np.linalg.norm(c-u2,axis=1))
        er[(z1<=0)|(z2<=0)]=1e6
        return er
    # Fit only on training points, then cross-check untouched pairs.
    candidates=np.clip(initial*np.exp(np.linspace(-.55,.55,100)),.05,20)
    scale=float(min(candidates,key=lambda s:float(np.median(errors(s)[train]))))
    e=errors(scale);held=e[hold];passed=held<=2.5
    if passed.sum()<8 or passed.mean()<.65 or np.median(held)>2.0 or np.mean(e<=2.5)<.65:
        raise ValueError("heldout cross-view reprojection failed")
    P2=K@np.c_[R2,scale*t2]
    out=[];accepted=[]
    for j,i in enumerate(ids):
        if e[j]>2.5:continue
        try:p=triangulate((u0[j],u1[j],u2[j]),(P0,P1,P2))
        except ValueError:continue
        err=[];positive=True
        for uv,P in zip((u0[j],u1[j],u2[j]),(P0,P1,P2)):
            q,z=project(P,p[None,:]);positive&=bool(z[0]>0);err.append(float(np.linalg.norm(q[0]-uv)))
        if positive and np.isfinite(p).all() and p[2]<250 and max(err)<=2.5:out.append(p);accepted.append(max(err))
    if len(out)<20:raise ValueError("joint triangulation insufficient")
    return {"points":np.round(out,4).tolist(),"point_count":len(out),"scans":2,"registered_links":1,"anchor_shared":True,"common_observations":len(ids),"relative_scale":round(scale,5),"holdout_count":len(hold),"holdout_inliers":int(passed.sum()),"holdout_median_px":round(float(np.median(held)),4),"joint_median_reprojection_px":round(float(np.median(accepted)),4),"metric":False,"scale":"shared anchor baseline; not metres","motion_allowed":False}
