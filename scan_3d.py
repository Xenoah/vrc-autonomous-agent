"""Sparse relative 3D from an actual supervised baseline. No absolute scale.
Intrinsics assumed, not calibrated; only output well-conditioned triangulated points.
"""
import argparse,json,math,time,uuid,numpy as np,cv2
from pathlib import Path
from capture_wgc import collect
from continuous_motion import pulse
from live_replay import append
cv2.setNumThreads(1)
def shot():
    f,_,_=collect(4,size=(640,480));return np.median(np.stack(f),axis=0).astype(np.float32)
def correspond(a,b,with_descriptors=False):
    h,w=a.shape;mask=np.full((h,w),255,np.uint8)
    mask[:int(h*.12),:]=0;mask[-int(h*.06):,:]=0;mask[:int(h*.36),int(w*.68):]=0
    orb=cv2.ORB_create(nfeatures=350,edgeThreshold=15,patchSize=25,fastThreshold=12)
    x,d=orb.detectAndCompute(np.clip(a*255,0,255).astype(np.uint8),mask);y,e=orb.detectAndCompute(np.clip(b*255,0,255).astype(np.uint8),mask)
    if d is None or e is None:raise ValueError("no descriptors")
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    good={}
    for k in bf.knnMatch(d,e,k=2):
        if len(k)==2 and k[0].distance<.78*k[1].distance:good[k[0].queryIdx]=k[0].trainIdx
    back={}
    for k in bf.knnMatch(e,d,k=2):
        if len(k)==2 and k[0].distance<.78*k[1].distance:back[k[0].queryIdx]=k[0].trainIdx
    pairs=[(i,j) for i,j in good.items() if back.get(j)==i]
    if len(pairs)<24:raise ValueError("insufficient mutual features")
    a=np.float32([x[i].pt for i,j in pairs]);b=np.float32([y[j].pt for i,j in pairs])
    return (a,b,d[[i for i,j in pairs]].copy()) if with_descriptors else (a,b)
def reconstruct(a,b,K,descriptors=None,anchor_ids=None):
    E,m=cv2.findEssentialMat(a,b,K,method=cv2.RANSAC,prob=.999,threshold=1.5)
    if E is None or E.shape!=(3,3):raise ValueError("degenerate essential")
    n,R,t,m2=cv2.recoverPose(E,a,b,K,mask=m)
    if n<20 or n/len(a)<.50:raise ValueError(f"cheirality support {n}/{len(a)}")
    ok=m2.ravel()!=0;x=a[ok];y=b[ok]
    ai=(np.linalg.inv(K)@np.c_[x,np.ones(len(x))].T).T
    bi=(np.linalg.inv(K)@np.c_[y,np.ones(len(y))].T).T@R
    ai/=np.linalg.norm(ai,axis=1,keepdims=True);bi/=np.linalg.norm(bi,axis=1,keepdims=True)
    par=np.degrees(np.arccos(np.clip((ai*bi).sum(1),-1,1)))
    if float(np.median(par))<.65:raise ValueError("insufficient parallax; rotation only")
    P1=K@np.c_[np.eye(3),np.zeros(3)];P2=K@np.c_[R,t]
    h=cv2.triangulatePoints(P1,P2,x.T,y.T);valid=np.abs(h[3])>1e-6
    source_indices=np.flatnonzero(ok)[valid]
    points=(h[:3,valid]/h[3,valid]).T;second=points@R.T+t.ravel()
    u=x[valid];v=y[valid]
    def proj(p):
        q=p@K.T;return q[:,:2]/q[:,2:]
    reproj=np.maximum(np.linalg.norm(proj(points)-u,axis=1),np.linalg.norm(proj(second)-v,axis=1))
    valid=np.isfinite(points).all(axis=1)&(points[:,2]>0)&(second[:,2]>0)&(points[:,2]<250)&(reproj<2.0)&(par[valid]>.35)
    points=points[valid]
    if len(points)<16:raise ValueError("insufficient triangulation")
    # Euler angles of recovered relative camera orientation, Z-Y-X convention.
    sy=math.hypot(R[0,0],R[1,0])
    rx=math.atan2(R[2,1],R[2,2]);ry=math.atan2(-R[2,0],sy);rz=math.atan2(R[1,0],R[0,0])
    result={"points":np.round(points,4).tolist(),"pose":{"rotation_matrix":np.round(R,6).tolist(),"roll_pitch_yaw_deg_zyx":[round(math.degrees(z),3) for z in (rx,ry,rz)],"translation_unit":np.round(t.ravel(),6).tolist()},"point_count":len(points),"mutual_matches":len(a),"median_parallax_deg":round(float(np.median(par)),3),"median_reprojection_px":round(float(np.median(reproj[valid])),4),"scale":"baseline_unit_not_metres"}
    if descriptors is not None:result["point_descriptors"]=descriptors[source_indices[valid]].tolist()
    if anchor_ids is not None:
        result["anchor_ids"]=np.asarray(anchor_ids)[source_indices[valid]].tolist()
        result["uv_anchor"]=u[valid].round(3).tolist();result["uv_view"]=v[valid].round(3).tolist()
    return result
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--world",required=True,help="Exact private world identity; required for future scan registration");p.add_argument("--direction",choices=("left","right"),default="right")
    for k in ("private-solo","owner-present","gameplay-visible","floor-clear","manual-stop-ready"):p.add_argument("--"+k,action="store_true")
    a=p.parse_args()
    if not(a.private_solo and a.owner_present and a.gameplay_visible and a.floor_clear and a.manual_stop_ready):p.error("fresh private supervised clear floor required")
    first=shot();r,_,perf=pulse(a.direction,kind="move",duration=.15);second=shot()
    expected="move_"+a.direction+"_visual"
    if r["actual"]!=expected or not r["stop"]:raise RuntimeError("baseline movement unclear; no triangulation")
    h,w=first.shape;K=np.array([[w/2,0,w/2],[0,w/2,h/2],[0,0,1.]],np.float64)
    # 90 degree horizontal FOV is an explicit provisional assumption, not calibration.
    points_a,points_b,descriptors=correspond(first,second,True)
    try:
        result=reconstruct(points_a,points_b,K,descriptors);result.update({"world_key":a.world,"scan_id":uuid.uuid4().hex,"source":"actual_vrchat_wgc","scale":"relative unit baseline; approximate FOV","intrinsics_assumed_hfov_deg":90,"metric":False,"movement":r,"raw_images_saved":False})
        path=Path(__file__).parent/"training-runs"/("relative-cloud-"+uuid.uuid4().hex[:8]+".json")
        path.write_text(json.dumps(result,ensure_ascii=False),encoding="utf-8")
        print(json.dumps({k:v for k,v in result.items() if k not in ("points","point_descriptors")}))
    except ValueError as exc:
        print(json.dumps({"status":"unverified","reason":str(exc),"matches":len(points_a),"movement":r,"point_cloud_saved":False}))
