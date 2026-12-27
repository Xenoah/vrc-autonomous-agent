"""Register two measured relative clouds only when common 3D ORB features exist."""
import numpy as np,cv2
from map_registration import register,register_coarse_relative
def merge(first,second):
    a=np.asarray(first["points"],dtype=float);b=np.asarray(second["points"],dtype=float)
    da=np.asarray(first["point_descriptors"],dtype=np.uint8);db=np.asarray(second["point_descriptors"],dtype=np.uint8)
    if da.shape!=(len(a),32) or db.shape!=(len(b),32):raise ValueError("missing point correspondence data")
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    good={}
    for m in bf.knnMatch(da,db,k=2):
        if len(m)==2 and m[0].distance<.72*m[1].distance:good[m[0].queryIdx]=m[0].trainIdx
    rev={}
    for m in bf.knnMatch(db,da,k=2):
        if len(m)==2 and m[0].distance<.72*m[1].distance:rev[m[0].queryIdx]=m[0].trainIdx
    pairs=[(i,j) for i,j in good.items() if rev.get(j)==i]
    if len(pairs)<12:raise ValueError("not enough shared reconstructed landmarks")
    x=np.array([b[j] for i,j in pairs]);y=np.array([a[i] for i,j in pairs])
    try:r=register(x,y,threshold=.12)
    except ValueError:r=register_coarse_relative(x,y)
    aligned=r["scale"]*(b@np.array(r["rotation"]).T)+np.array(r["translation"])
    return {"points":np.vstack([a,aligned]).tolist(),"registration":r,"metric":False,"shared_correspondences":len(pairs)}
