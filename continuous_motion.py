"""Bounded continuous WGC tracking while a single yaw pulse is executed.
No pixel data is saved. A short pulse rather than a large blind turn prevents
breaks in feature overlap. Tracking failure halts further input, not the observer.
"""
import time,threading,socket,json,uuid
import numpy as np,cv2
from PIL import Image
from live_replay import window,listener_matches,digital_look_packet,look_packet,append,osc_string
import struct
cv2.setNumThreads(1)
def step_flow(a,b):
    h,w=a.shape;mask=np.full((h,w),255,np.uint8)
    mask[:int(h*.12)]=0;mask[-int(h*.08):]=0
    mask[:int(h*.36),int(w*.68):]=0
    a=np.clip(a*255,0,255).astype(np.uint8);b=np.clip(b*255,0,255).astype(np.uint8)
    p=cv2.goodFeaturesToTrack(a,120,.012,6,mask=mask)
    if p is None or len(p)<14:return None
    q,ok,_=cv2.calcOpticalFlowPyrLK(a,b,p,None,winSize=(21,21),maxLevel=3)
    if q is None:return None
    back,ok2,_=cv2.calcOpticalFlowPyrLK(b,a,q,None,winSize=(21,21),maxLevel=3)
    if back is None:return None
    good=(ok.ravel()==1)&(ok2.ravel()==1)&(np.linalg.norm((back-p).reshape(-1,2),axis=1)<1.5)
    x=p[good].reshape(-1,2);y=q[good].reshape(-1,2)
    if len(x)<12:return None
    mat,inl=cv2.estimateAffinePartial2D(x,y,method=cv2.RANSAC,ransacReprojThreshold=2.)
    if mat is None or inl is None:return None
    k=inl.ravel().astype(bool)
    if k.sum()<12 or k.mean()<.60:return None
    dx,dy=np.median(y[k]-x[k],axis=0)
    return float(dx),float(dy),int(k.sum())
def grade_sequence(frames,ts,tstart,tend):
    pairs=[];gap=0;max_gap=0
    for i in range(1,len(frames)):
        d=step_flow(frames[i-1],frames[i])
        if d is not None:pairs.append((ts[i],*d));gap=0
        else:gap+=1;max_gap=max(max_gap,gap)
    moving=[p for p in pairs if tstart-.03<=p[0]<=tend+.15]
    settling=[p for p in pairs if p[0]>=tend+.20]
    if len(moving)<2 or len(settling)<2:return {"actual":"unknown","stop":False,"valid_pairs":len(pairs),"reason":"insufficient frame overlap"}
    dx=sum(p[1] for p in moving);dy=sum(p[2] for p in moving)
    strong=[p for p in moving if abs(p[1])>=.6]
    consensus=sum(1 for p in strong if np.sign(p[1])==np.sign(dx))/max(1,len(strong))
    vertical=np.cumsum([x[2] for x in pairs]);vertical_excursion=float(np.max(np.abs(vertical)))
    actual="look_left" if dx>5 and consensus>=.7 and abs(dx)>abs(dy) else "look_right" if dx<-5 and consensus>=.7 and abs(dx)>abs(dy) else "unknown"
    stopped=all(abs(p[1])<.8 and abs(p[2])<.8 for p in settling[-3:])
    return {"actual":actual,"stop":stopped,"delta_x_px":round(dx,3),"delta_y_px":round(dy,3),"valid_pairs":len(pairs),"tracked_pair_frames":len(moving),"consensus":round(consensus,3),"tail":len(settling),"tracking_coverage":round(len(pairs)/max(1,len(frames)-1),4),"max_missing_pairs":max_gap,"vertical_excursion_px":round(vertical_excursion,3),"vertical_net_px":round(float(vertical[-1]),3)}
def movement_packet(direction,value):
    if direction not in ("forward","backward","left","right","jump") or type(value)!=int or value not in (0,1):raise ValueError("invalid movement")
    suffix={"forward":"MoveForward","backward":"MoveBackward","left":"MoveLeft","right":"MoveRight","jump":"Jump"}[direction]
    return osc_string("/input/"+suffix)+osc_string(",i")+struct.pack(">i",value)
def pulse(direction,kind="look",duration=None,admit=None):
    if kind not in ("look","fine_look","move","compound","step_jump"):raise ValueError("bad kind")
    if kind in ("look","fine_look","compound") and direction not in ("left","right"):raise ValueError("bad direction")
    if kind=="step_jump" and direction!="forward":raise ValueError("bounded forward jump only")
    if kind=="move" and direction not in ("forward","backward","left","right","jump"):raise ValueError("bad movement")
    if duration is None:duration=.075 if kind=="look" else .10
    if not (.020 if kind=="fine_look" else .05)<=duration<=.20 or (kind in ("look","fine_look","compound") and duration>.10) or (direction=="jump" and duration>.10) or (kind=="step_jump" and duration>.20):raise ValueError("bounded pulse duration")
    from windows_capture import WindowsCapture
    hwnd,pid=window()
    if not listener_matches(pid):raise RuntimeError("OSC unavailable")
    ready=threading.Event();closed=threading.Event()
    images=[];ts=[];error=[]
    cap=WindowsCapture(window_hwnd=hwnd,cursor_capture=False,draw_border=True,secondary_window=False)
    @cap.event
    def on_frame_arrived(frame,control):
        try:
            if len(images)>=60:control.stop();return
            rgb=frame.frame_buffer[:,:,:3][:,:,::-1].copy()
            a=np.asarray(Image.fromarray(rgb).convert("L").resize((320,240),Image.Resampling.BILINEAR),dtype=np.float32)/255
            if a.std()<.025:raise ValueError("blank frame")
            images.append(a);ts.append(time.monotonic())
            if len(images)>=4:ready.set()
        except Exception as e:error.append(type(e).__name__);ready.set();control.stop()
    @cap.event
    def on_closed():closed.set();ready.set()
    ctrl=cap.start_free_threaded();t0=time.monotonic()
    try:
        if not ready.wait(3) or error or closed.is_set() or len(images)<4:raise RuntimeError("capture not ready")
        if admit is not None and admit() is not True:raise RuntimeError("fresh handoff lost before pulse")
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
            def packets(v):
                if kind=="look":return [digital_look_packet(direction,v)]
                if kind=="fine_look":return [digital_look_packet(direction,v)]
                if kind=="move":return [movement_packet(direction,v)]
                if kind=="step_jump":return [movement_packet("forward",v),movement_packet("jump",v)]
                run=osc_string("/input/Run")+osc_string(",i")+struct.pack(">i",v)
                if v==1:return [run,movement_packet("forward",v),movement_packet("jump",v),digital_look_packet(direction,v)]
                return [movement_packet("forward",v),movement_packet("jump",v),digital_look_packet(direction,v),run]
            def send(v):
                for packet in packets(v):s.sendto(packet,("127.0.0.1",9000))
            def safety_release():
                with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as reset:
                    for _ in range(5):
                        for packet in packets(0):reset.sendto(packet,("127.0.0.1",9000))
                        time.sleep(.025)
            watchdog=threading.Timer(duration+.12,safety_release);watchdog.daemon=True
            for _ in range(3):send(0)
            start=time.monotonic()
            try:
                if admit is not None and admit() is not True:raise RuntimeError("fresh handoff lost before positive input")
                watchdog.start();send(1);time.sleep(duration)
            finally:
                for _ in range(5):send(0);time.sleep(.025)
            end=time.monotonic()
            time.sleep(1.10 if kind in ("compound","step_jump") or (kind=="move" and direction=="jump") else .40)
    finally:
        ctrl.stop();ctrl.wait()
    if error or len(images)<8:raise RuntimeError("capture interrupted after pulse")
    result=grade_sequence(images,ts,start,end)
    if kind=="move":
        # Direction from yaw-only estimator cannot certify movement. Only
        # stop evidence, and structural observation, are admitted here.
        from vision_motion import match_background
        match=match_background(images[0],images[-1]);result["actual"]="unknown";result["metric_position"]=False
        if match is None or len(match[0])<40 or match[2]<.8:
            dense=match_background(images[0],images[-1],nfeatures=380)
            if dense is not None and (match is None or (len(dense[0])>=40 and dense[2]>=.8)):match=dense;result["adaptive_match_features"]=380
        if match is not None:
            a,b,ratio=match;delta=b-a;center=np.array([160.,120.]);radial=a-center
            radial_amount=(delta*radial).sum(axis=1)/np.maximum(np.linalg.norm(radial,axis=1),1.)
            dx=float(np.median(delta[:,0]));rad=float(np.median(radial_amount))
            noise=.05
            stable=match_background(images[0],images[2])
            if stable is not None:
                sa,sb,sratio=stable;sr=sa-center
                noise=abs(float(np.median(((sb-sa)*sr).sum(axis=1)/np.maximum(np.linalg.norm(sr,axis=1),1.))))
            threshold=max(.50,min(1.25,.45+3*noise))
            support=float(np.mean(np.sign(radial_amount)==np.sign(rad)))
            fit,fitmask=cv2.estimateAffinePartial2D(a,b,method=cv2.RANSAC,ransacReprojThreshold=1.5)
            scale=float(np.hypot(fit[0,0],fit[1,0])-1.) if fit is not None else 0.
            fit_support=float(fitmask.mean()) if fitmask is not None else 0.
            # In a pitched camera the vanishing point need not be image center.
            # A consistent scale change supplies secondary evidence, never
            # absolute displacement or a direction based on input alone.
            forward_evidence=(rad>threshold and support>=.55) or (scale>.003 and fit_support>=.75 and rad>0)
            backward_evidence=(rad<-threshold and support>=.55) or (scale<-.003 and fit_support>=.75 and rad<0)

            result.update({"reference_dx_px":round(dx,3),"radial_px":round(rad,3),"reference_inliers":len(a),"reference_inlier_fraction":round(ratio,3),"stationary_radial_noise_px":round(noise,3),"radial_threshold_px":round(threshold,3),"radial_direction_support":round(support,3),"duration_ms":round(duration*1000),"affine_scale_delta":round(scale,5),"affine_support":round(fit_support,3)})

            if result["stop"]:
                if direction=="forward" and forward_evidence and len(a)>=40 and ratio>=.8:result["actual"]="move_forward_visual"
                elif direction=="backward" and backward_evidence and len(a)>=40 and ratio>=.8:result["actual"]="move_backward_visual"
                elif direction=="left" and dx>1.5:result["actual"]="move_left_visual"
                elif direction=="right" and dx<-1.5:result["actual"]="move_right_visual"
                elif direction=="jump" and result.get("vertical_excursion_px",0)>4 and abs(result.get("vertical_net_px",999))<3:result["actual"]="jump_visual"

        if result['actual']=='unknown' and direction in ('forward','backward') and result.get('stop') and result.get('tracking_coverage',0)>=.85 and result.get('max_missing_pairs',99)<=3:
            from vision_motion import radial_lk_evidence
            lk=radial_lk_evidence(images[0],images[-1]);noise=radial_lk_evidence(images[0],images[2])
            if lk and noise is None:
                result.update(lk)
                rad=lk['radial_lk_px']
                if (direction=='forward' and rad>1.) or (direction=='backward' and rad<-1.):result['actual']='move_'+direction+'_visual'
    if kind=="step_jump":
        from terrain_guard import grade_step
        result["terrain"]=grade_step(result)
        result["actual"]="step_jump_observed" if result["terrain"]["state"] =="JUMP_OBSERVED_TRANSLATION_AMBIGUOUS" else "unknown"
        result["metric_position"]=False
    if kind=="compound":
        # Separate tracking and stop from actual speed/height/distance.
        expected="look_"+direction
        result["metric_position"]=False
        result["compound_tracking_ok"]=bool(result.get("actual")==expected and result.get("stop") and result.get("tracking_coverage",0)>=.85 and result.get("max_missing_pairs",99)<=3 and result.get("vertical_excursion_px",0)>=4)
    return result,images[-1],{"frames":len(images),"elapsed_s":round(time.monotonic()-t0,3)}
