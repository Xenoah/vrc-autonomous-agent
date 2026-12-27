"""Local YOLOX-Nano COCO candidate detector. Anonymous visual shapes only.
Official model: https://github.com/Megvii-BaseDetection/YOLOX/tree/main/demo/ONNXRuntime
No model redistribution, no identity, no safe-motion authority or OCR.
"""
from pathlib import Path
import threading,time,hashlib
import numpy as np,cv2
from semantic_perception import hud_candidate,HUD_REGIONS,track_boxes,overlap
ROOT=Path(__file__).parent
MODEL=ROOT/"deps/models/yolox_nano.onnx"
SIZE=416
# COCO category indexes; vending machine is not a COCO category.
CLASSES={0:("avatar","person"),56:("object","chair"),57:("object","couch"),58:("object","plant"),59:("object","bed"),60:("object","table"),62:("object","screen"),72:("object","refrigerator"),13:("bench","bench")}
def prep(rgb,exclude_hud=True):
    h,w=rgb.shape[:2];r=min(SIZE/w,SIZE/h);im=rgb.copy()
    if exclude_hud:
        for x,y,X,Y in HUD_REGIONS:im[int(y*h):int(Y*h),int(x*w):int(X*w)]=24
    canvas=np.full((SIZE,SIZE,3),114,dtype=np.uint8)
    bgr=cv2.resize(im[:,:,::-1],(int(w*r),int(h*r)),interpolation=cv2.INTER_LINEAR);canvas[:bgr.shape[0],:bgr.shape[1]]=bgr
    return np.ascontiguousarray(canvas.transpose(2,0,1),dtype=np.float32)[None,...],r
def decode(pred,ratio,w,h,exclude_hud=True,threshold=.38):
    a=np.asarray(pred,dtype=np.float32).reshape(-1,85).copy()
    if len(a)!=3549 or not np.isfinite(a).all():raise ValueError("unexpected YOLOX Nano output")
    grids=[];stride=[]
    for s in (8,16,32):
        y,x=np.mgrid[:SIZE//s,:SIZE//s];grids.append(np.column_stack((x.ravel(),y.ravel())));stride.extend([s]*x.size)
    g=np.vstack(grids);ss=np.array(stride,dtype=np.float32)
    centers=(a[:,:2]+g)*ss[:,None];wh=np.exp(np.clip(a[:,2:4],-10,10))*ss[:,None]
    xy=np.column_stack((centers-wh/2,centers+wh/2))/ratio
    conf=a[:,4:5]*a[:,5:];idx=np.argmax(conf,axis=1);score=conf[np.arange(len(a)),idx]
    candidates=[]
    for i in np.flatnonzero(score>=threshold):
        k=int(idx[i])
        if k not in CLASSES:continue
        x,y,X,Y=xy[i]/np.array([w,h,w,h]);b=np.clip([x,y,X,Y],0,1).tolist()
        if not b[2]-b[0]>.015 or not b[3]-b[1]>.025 or (exclude_hud and hud_candidate(b)):continue
        kind,name=CLASSES[k];candidates.append({"kind":kind,"box":b,"confidence":None,"detector_score":float(score[i]),"source":"yolox_hint","category":name})
    # Simple class-wise IoU suppression, max 12 visible candidates.
    kept=[]
    for c in sorted(candidates,key=lambda x:x["detector_score"],reverse=True):
        b=c["box"]
        skip=False
        for v in kept:
            if c["category"]!=v["category"]:continue
            q=v["box"];inter=max(0,min(b[2],q[2])-max(b[0],q[0]))*max(0,min(b[3],q[3])-max(b[1],q[1]))
            union=(b[2]-b[0])*(b[3]-b[1])+(q[2]-q[0])*(q[3]-q[1])-inter
            if union>0 and inter/union>.45:skip=True;break
        if not skip:kept.append(c)
        if len(kept)>=12:break
    return kept
class FastDetector:
    def __init__(self,path=MODEL):
        if not path.is_file():raise FileNotFoundError("optional official Nano model not installed")
        if hashlib.sha256(path.read_bytes()).hexdigest()!="c789161ed43c8269fcd4e67c67eeeb4e80c622da2eb296a20bc6007bd18a0b7d":raise ValueError("model identity mismatch")
        import onnxruntime as ort
        so=ort.SessionOptions();so.intra_op_num_threads=2;so.inter_op_num_threads=1;so.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        self.s=ort.InferenceSession(str(path),sess_options=so,providers=["CPUExecutionProvider"])
        self.input=self.s.get_inputs()[0].name
    def infer(self,rgb,exclude_hud=True):
        a,r=prep(rgb,exclude_hud);o=self.s.run(None,{self.input:a})[0]
        return decode(o,r,rgb.shape[1],rgb.shape[0],exclude_hud)
class FastWorker:
    def __init__(self,detector,interval=.20):
        self.detector=detector;self.interval=interval;self.lock=threading.Lock();self.busy=False;self.last=-1e9;self.result=None;self.latency=None
    def submit(self,rgb,mono,revision):
        t=time.monotonic()
        with self.lock:
            if self.busy or t-self.last<self.interval:return False
            self.busy=True;self.last=t
        image=rgb.copy();gray=mono.copy()
        def work():
            start=time.perf_counter()
            try:
                r=self.detector.infer(image)
                with self.lock:self.result=(time.monotonic(),gray,revision,r);self.latency=round((time.perf_counter()-start)*1000,2)
            except Exception:
                with self.lock:self.result=None
            finally:
                with self.lock:self.busy=False
        threading.Thread(target=work,daemon=True).start();return True
    def current(self,mono,revision):
        now=time.monotonic()
        with self.lock:r=self.result;ms=self.latency
        if r is None:return [],ms
        t,ref,rev,boxes=r
        if rev!=revision or ref.shape!=mono.shape or not 0<=now-t<=.8:return [],ms
        if np.mean(np.abs(ref-mono))<=.025:
            h,w=mono.shape;out=[]
            for item in boxes:
                x,y,X,Y=item["box"];x,y,X,Y=int(x*w),int(y*h),int(X*w),int(Y*h)
                if X>x and Y>y and np.mean(np.abs(mono[y:Y,x:X]-ref[y:Y,x:X]))<=.045:out.append(item)
            return out,ms
        if now-t<=.4:return track_boxes(ref,mono,boxes),ms
        return [],ms
def capture_rgb():
    from windows_capture import WindowsCapture
    from live_replay import window
    hwnd,_=window();done=threading.Event();imgs=[]
    c=WindowsCapture(window_hwnd=hwnd,cursor_capture=False,draw_border=True,secondary_window=False)
    @c.event
    def on_frame_arrived(frame,control):
        imgs.append(frame.frame_buffer[:,:,:3][:,:,::-1].copy());done.set();control.stop()
    @c.event
    def on_closed():done.set()
    ctrl=c.start_free_threaded()
    try:done.wait(3)
    finally:ctrl.stop();ctrl.wait()
    if not imgs or np.std(imgs[0])<5:raise RuntimeError("capture unavailable")
    return imgs[0]
if __name__=="__main__":
    import json,statistics
    im=capture_rgb();d=FastDetector()
    durations=[];r=[]
    for i in range(10):
        t=time.perf_counter();r=d.infer(im);durations.append((time.perf_counter()-t)*1000)
    print(json.dumps({"role":"actual game frame, HUD masked, no ground truth","first_ms":round(durations[0],2),"median_ms":round(statistics.median(durations[1:]),2),"p95_ms":round(float(np.percentile(durations[1:],95)),2),"candidates":[{"kind":x["kind"],"category":x["category"],"score":round(x["detector_score"],3)} for x in r],"raw_images_saved":False,"input_sent":False}))
