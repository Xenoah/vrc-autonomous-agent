"""Conservative floor and vertical-trial observations. Never certify depth from RGB alone."""
import numpy as np,cv2
def ground_signature(gray):
    if gray.ndim!=2 or min(gray.shape)<120 or not np.isfinite(gray).all():raise ValueError("invalid frame")
    h,w=gray.shape;roi=np.clip(gray[int(.66*h):int(.93*h),int(.25*w):int(.75*w)],0,1)
    gx=cv2.Sobel(roi.astype(np.float32),cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(roi.astype(np.float32),cv2.CV_32F,0,1,ksize=3)
    grad=np.hypot(gx,gy)
    hist,_=np.histogram(roi,bins=12,range=(0,1));hist=hist/max(1,hist.sum())
    tiles=[]
    for a in np.array_split(roi,3,axis=0):
        for b in np.array_split(a,3,axis=1):tiles.extend([float(b.mean()),float(b.std())])
    corners=cv2.goodFeaturesToTrack(np.uint8(roi*255),80,.012,4)
    return {"vec":np.r_[hist,tiles,float(np.mean(grad)),float(np.std(grad))].tolist(),"corners":len(corners) if corners is not None else 0,"dark_fraction":float((roi<.035).mean()),"std":float(roi.std())}
def floor_hint(gray,teacher_ground=()):
    d=ground_signature(gray);x=np.asarray(d["vec"])
    if d["dark_fraction"]>.65 or d["std"]<.015:return {"state":"EDGE_OR_UNKNOWN","motion_allowed":False,"reason":"dark/textureless near floor"}
    distances=[float(np.mean(np.abs(x-np.asarray(q)))) for q in teacher_ground if np.asarray(q).shape==x.shape and np.isfinite(q).all()]
    if distances and min(distances)<.035 and d["corners"]>=8:
        return {"state":"KNOWN_FLOOR_APPEARANCE","motion_allowed":False,"distance":round(min(distances),4),"reason":"appearance only; teacher/geometry required"}
    return {"state":"UNKNOWN_FLOOR","motion_allowed":False,"reason":"no verified floor reference"}
def grade_vertical(scores,teacher_target=False):
    coverage=float(scores.get("tracking_coverage",0));gap=scores.get("max_missing_pairs",99)
    exc=float(scores.get("vertical_excursion_px",0));net=float(scores.get("vertical_net_px",0))
    if not np.isfinite([coverage,exc,net]).all() or coverage<.85 or gap>3:return {"state":"UNVERIFIED","traversable":False}
    if not scores.get("stop"):
        return {"state":"FALL_OR_UNSTABLE_HINT" if net<-4 or exc>=8 else "UNVERIFIED","traversable":False}
    if exc<4:return {"state":"NO_CONFIRMED_JUMP","traversable":False}
    if abs(net)<3:return {"state":"JUMP_RETURNED_VISUAL","traversable":False}
    if net>4:return {"state":"HIGHER_LANDING_HINT","traversable":False,"teacher_target":bool(teacher_target)}
    if net<-4:return {"state":"LOWER_LANDING_OR_FALL_HINT","traversable":False}
    return {"state":"UNVERIFIED","traversable":False}

def grade_step(scores):
    """During translation, vertical image drift also contains perspective change.
    Preserve the raw hint for review, but never infer landing elevation from it.
    """
    prior=grade_vertical(scores,teacher_target=True)
    hint=prior['state']
    if hint in ('JUMP_RETURNED_VISUAL','HIGHER_LANDING_HINT','LOWER_LANDING_OR_FALL_HINT'):
        return {'state':'JUMP_OBSERVED_TRANSLATION_AMBIGUOUS','raw_pixel_hint':hint,'traversable':False,'teacher_review_required':True}
    return prior