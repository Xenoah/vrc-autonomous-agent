"""Low-cost visual motion evidence, not metric navigation.

A direction estimate is valid only with enough consistent background matches.
3D from monocular images is relative; calibration/known baseline needed for scale.
"""
import numpy as np
import cv2
cv2.setNumThreads(1)
def u8(a):
    return np.clip(a*255,0,255).astype(np.uint8)
def match_background(first,second):
    if first.shape!=second.shape or first.ndim!=2:return None
    h,w=first.shape
    if min(h,w)<100:return None
    mask=np.full((h,w),255,np.uint8)
    mask[:int(h*.11),:]=0;mask[-int(h*.08):,:]=0
    mask[:int(h*.35),int(w*.68):]=0 # self-view and HUD
    orb=cv2.ORB_create(nfeatures=160,edgeThreshold=10,patchSize=21,fastThreshold=12)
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
