"""Low-cost visual motion evidence, not metric navigation.

A direction estimate is valid only with enough consistent background matches.
3D from monocular images is relative; calibration/known baseline needed for scale.
"""
import numpy as np
import cv2
cv2.setNumThreads(1)
def u8(a):
    return np.clip(a*255,0,255).astype(np.uint8)
def match_background(first,second,nfeatures=160):
    if first.shape!=second.shape or first.ndim!=2:return None
    h,w=first.shape
    if min(h,w)<100:return None
    mask=np.full((h,w),255,np.uint8)
    mask[:int(h*.11),:]=0;mask[-int(h*.08):,:]=0
    mask[:int(h*.35),int(w*.68):]=0 # self-view and HUD
    if not 160<=nfeatures<=500:raise ValueError("bounded features")
    orb=cv2.ORB_create(nfeatures=nfeatures,edgeThreshold=10,patchSize=21,fastThreshold=12)
    p,d=orb.detectAndCompute(u8(first),mask);q,e=orb.detectAndCompute(u8(second),mask)
    if d is None or e is None or len(d)<15 or len(e)<15:return None
    good=[]
    for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d,e,k=2):
        if len(m)==2 and m[0].distance<.76*m[1].distance:good.append(m[0])
    if len(good)<12:return None
    a=np.float32([p[z.queryIdx].pt for z in good]);b=np.float32([q[z.trainIdx].pt for z in good])
    H,inliers=cv2.findHomography(a,b,cv2.RANSAC,3.0)
    if H is None or inliers is None:return None
    ok=inliers.ravel().astype(bool)
    if ok.sum()<10 or ok.mean()<.55:return None
    return a[ok],b[ok],float(ok.mean())
def flow(first,second):
    r=match_background(first,second)
    if r is None:return {"direction":"unknown","reason":"insufficient_consensus"}
    a,b,ratio=r;delta=b-a;dx=float(np.median(delta[:,0]));dy=float(np.median(delta[:,1]))
    sign=float(np.mean(np.sign(delta[:,0])==np.sign(dx)))
    if abs(dx)<=1.5 and abs(dy)<=1.5:direction="stationary"
    elif abs(dx)>=5 and sign>=.75 and abs(dx)>abs(dy)*1.2:direction="look_left" if dx>0 else "look_right"
    else:direction="unknown"
    return {"direction":direction,"dx_px":round(dx,3),"dy_px":round(dy,3),"inliers":len(a),"inlier_fraction":round(ratio,3),"horizontal_consensus":round(sign,3)}
def metric_points(a,b,K,known_baseline_m):
    if not .05<=known_baseline_m<=2 or len(a)<12:raise ValueError("known translation baseline required")
    E,mask=cv2.findEssentialMat(a,b,K,method=cv2.RANSAC,prob=.999,threshold=1.)
    if E is None or E.shape!=(3,3):raise ValueError("degenerate essential matrix")
    n,R,t,pose_mask=cv2.recoverPose(E,a,b,K,mask=mask)
    if n<12 or n/len(a)<.65:raise ValueError("pose recovery insufficient")
    good=pose_mask.ravel()!=0
    # Reject low parallax (rotation-only) after aligning bearing rays.
    ra=(np.linalg.inv(K)@np.c_[a[good],np.ones(sum(good))].T).T
    rb=(np.linalg.inv(K)@np.c_[b[good],np.ones(sum(good))].T).T@R
    ra/=np.linalg.norm(ra,axis=1,keepdims=True);rb/=np.linalg.norm(rb,axis=1,keepdims=True)
    parallax=float(np.median(np.degrees(np.arccos(np.clip((ra*rb).sum(1),-1,1)))))
    if parallax<1.:raise ValueError("rotation or insufficient parallax")
    P1=K@np.c_[np.eye(3),np.zeros(3)];P2=K@np.c_[R,t*known_baseline_m]
    homog=cv2.triangulatePoints(P1,P2,a[good].T,b[good].T)
    valid=np.abs(homog[3])>1e-6
    points=(homog[:3,valid]/homog[3,valid]).T
    second_points=points@R.T+t.ravel()*known_baseline_m
    valid=np.isfinite(points).all(axis=1)&(points[:,2]>0)&(second_points[:,2]>0)
    if valid.sum()<12:raise ValueError("insufficient positive depth")
    return points[valid],parallax

def radial_lk_evidence(first, second):
    """Independently verify radial optical flow without a planar homography.
    Mixed-depth scenes can reject valid ORB correspondences in homography RANSAC.
    Four quadrants and forward/backward checks reject isolated moving objects.
    """
    if first.shape!=second.shape or first.ndim!=2:return None
    h,w=first.shape;mask=np.full((h,w),255,np.uint8)
    mask[:int(h*.12)]=0;mask[-int(h*.08):]=0;mask[:int(h*.36),int(w*.68):]=0
    f,b=u8(first),u8(second)
    p=cv2.goodFeaturesToTrack(f,240,.012,5,mask=mask)
    if p is None or len(p)<40:return None
    q,ok,_=cv2.calcOpticalFlowPyrLK(f,b,p,None,winSize=(25,25),maxLevel=3)
    if q is None or ok is None:return None
    back,ok2,_=cv2.calcOpticalFlowPyrLK(b,f,q,None,winSize=(25,25),maxLevel=3)
    if back is None or ok2 is None:return None
    good=(ok.ravel()==1)&(ok2.ravel()==1)&(np.linalg.norm((back-p).reshape(-1,2),axis=1)<1.0)
    x=p[good].reshape(-1,2);y=q[good].reshape(-1,2)
    if len(x)<40 or good.mean()<.60:return None
    c=np.array([w/2,h/2]);r=x-c;n=np.linalg.norm(r,axis=1);d=y-x
    use=n>12;r=r[use];d=d[use];n=n[use]
    radial=(d*r).sum(axis=1)/n
    med=float(np.median(radial));support=float(np.mean(np.sign(radial)==np.sign(med)))
    quadrants=[]
    for a in (-1,1):
        for b in (-1,1):
            k=(np.sign(r[:,0])==a)&(np.sign(r[:,1])==b)
            if k.sum()>=8:quadrants.append(float(np.median(radial[k])))
    if len(quadrants)<4 or abs(med)<.6 or support<.78 or not all(np.sign(v)==np.sign(med) and abs(v)>.25 for v in quadrants):return None
    return {'radial_lk_px':round(med,3),'radial_lk_support':round(support,3),'radial_lk_tracks':len(radial),'radial_lk_quadrants':[round(v,3) for v in quadrants],'radial_lk_fb_fraction':round(float(good.mean()),3)}