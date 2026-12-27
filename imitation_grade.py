"""Teacher/student trajectory grading; visual imitation is not metric control."""
import numpy as np
def grade(teacher,student,*,same_landmark,stopped_teacher,stopped_student,metric=False):
    # input: short [dx,dy,rotation_x,rotation_y,rotation_z] increments, not absolute or personal locations.
    a=np.asarray(teacher,dtype=float);b=np.asarray(student,dtype=float)
    if not same_landmark or not stopped_teacher or not stopped_student or a.ndim!=2 or b.ndim!=2 or a.shape[1:]!=(5,) or b.shape[1:]!=(5,) or not 4<=len(a)<=128 or not 4<=len(b)<=128 or not np.isfinite(a).all() or not np.isfinite(b).all():
        return {"grade":"unverified","promote":False,"metric":False}
    ma=np.cumsum(a,axis=0);mb=np.cumsum(b,axis=0)
    # Normalize per-axis teacher range; do not silently reward omitted or reversed motion.
    scale=np.maximum(np.max(np.abs(ma),axis=0),.5)
    a=ma/scale;b=mb/scale
    # Dynamic time warping, constrained path; different sample timings permitted.
    cost=np.full((len(a)+1,len(b)+1),np.inf);cost[0,0]=0
    for i in range(1,len(a)+1):
        for j in range(1,len(b)+1):
            if abs(i/len(a)-j/len(b))>.30:continue
            v=float(np.linalg.norm(a[i-1]-b[j-1]));cost[i,j]=v+min(cost[i-1,j],cost[i,j-1],cost[i-1,j-1])
    error=float(cost[-1,-1]/max(len(a),len(b)));end=float(np.linalg.norm(a[-1]-b[-1]))
    result="visual_trajectory_match" if error<=.25 and end<=.35 else "mismatch"
    return {"grade":result,"trajectory_error":round(error,4),"endpoint_error":round(end,4),"promote":False,"metric":False,"metric_input_claim_ignored":bool(metric)}
