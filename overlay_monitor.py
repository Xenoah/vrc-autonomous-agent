"""Read-only observer and non-activating local overlay.
No hooks, injection, input or desktop-wide capture. Exact game HWND only.
Raw frames stay in memory; overlay hidden unless game is foreground.
"""
import argparse,threading,time,json,ctypes
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from live_replay import window
from continuous_motion import step_flow
from scan_3d import correspond,reconstruct
from recovery import Recovery
cv2.setNumThreads(1)
ROOT=Path(__file__).parent/"training-runs"
STATUS=ROOT/"vision-status.json"
STOP=ROOT/"overlay-stop.flag"
def features(a):
    p=cv2.goodFeaturesToTrack(np.clip(a*255,0,255).astype(np.uint8),100,.018,7)
    if p is None:return []
    h,w=a.shape
    return [[round(float(x)/w,4),round(float(y)/h,4)] for x,y in p[:,0,:] if .12<y/h<.90 and not(y/h<.35 and x/w>.68)]
def pose_estimate(a,b):
    h,w=a.shape
    if a.shape!=b.shape:return None
    K=np.array([[w/2,0,w/2],[0,w/2,h/2],[0,0,1.]],np.float64)
    try:
        x,y=correspond(a,b);d=reconstruct(x,y,K);R=np.array(d["pose"]["rotation_matrix"]);t=np.array(d["pose"]["translation_unit"])
        return {"translation_unit":np.round(-R.T@t,4).tolist(),"rotation_matrix":np.round(R.T,5).tolist(),"points":d["point_count"],"quality_px":d["median_reprojection_px"],"metric":False,"fov_assumed":90}
    except (ValueError,cv2.error):return None
class Observer:
    def __init__(self,hwnd):
        self.hwnd=hwnd;self.lock=threading.Lock();self.latest={"state":"WAIT","points":[]};self.prev=None;self.key=None;self.last=0;self.last_pose=0;self.rate=5;self.recovery=Recovery();self.count=0;self.last_write=0;self.closed=False
    def process(self,frame):
        now=time.monotonic()
        if now-self.last<1/self.rate:return
        self.last=now;t0=time.perf_counter()
        rgb=frame.frame_buffer[:,:,:3][:,:,::-1].copy()
        a=np.asarray(Image.fromarray(rgb).convert("L").resize((320,240),Image.Resampling.BILINEAR),dtype=np.float32)/255
        pts=features(a) if a.std()>.025 else []
        f=step_flow(self.prev,a) if self.prev is not None and len(pts)>=20 else None
        valid=len(pts)>=20 and (self.prev is None or f is not None)
        motion=bool(f and(abs(f[0])>.8 or abs(f[1])>.8))
        self.rate=15 if motion else 5
        state=self.recovery.update(now,valid=valid,world_loading=a.std()<=.025)
        pose=None
        if valid and motion and self.key is not None and now-self.last_pose>=.8:
            self.last_pose=now;pose=pose_estimate(self.key,a)
            self.key=a.copy()
        elif self.key is None or not valid:self.key=a.copy() if valid else None
        if valid:self.prev=a
        else:self.prev=None
        data={"state":state["state"],"points":pts,"count":len(pts),"flow_px":list(f[:2]) if f else None,
            "track_inliers":f[2] if f else 0,"sample_fps":self.rate,"pose":pose,"metric":False,"captured_window_only":True,
            "processing_ms":round((time.perf_counter()-t0)*1000,3),"updated":time.time()}
        if now-self.last_write>=.5:
            ROOT.mkdir(exist_ok=True)
            tmp=STATUS.with_suffix(".tmp")
            try:tmp.write_text(json.dumps(data),encoding="utf-8");tmp.replace(STATUS);self.last_write=now
            except OSError:pass
        with self.lock:self.latest=data
        self.count+=1
    def start(self):
        from windows_capture import WindowsCapture
        cap=WindowsCapture(window_hwnd=self.hwnd,cursor_capture=False,draw_border=True,secondary_window=False,minimum_update_interval=66)
        @cap.event
        def on_frame_arrived(frame,control):
            if STOP.exists():self.closed=True;control.stop();return
            try:self.process(frame)
            except Exception:self.closed=True;control.stop()
        @cap.event
        def on_closed():self.closed=True
        return cap,cap.start_free_threaded()
def overlay(hwnd,observer):
    import tkinter as tk
    from ctypes import wintypes
    u=ctypes.windll.user32
    root=tk.Tk();root.withdraw();root.overrideredirect(True)
    root.configure(bg="#010101");root.wm_attributes("-transparentcolor","#010101");root.wm_attributes("-topmost",True)
    canvas=tk.Canvas(root,background="#010101",highlightthickness=0);canvas.pack(fill="both",expand=True)
    root.update_idletasks();ow=u.GetParent(root.winfo_id()) or root.winfo_id()
    GWL_EXSTYLE=-20;WS_EX_TRANSPARENT=0x20;WS_EX_NOACTIVATE=0x08000000;WS_EX_TOOLWINDOW=0x80
    style=u.GetWindowLongW(ow,GWL_EXSTYLE)
    u.SetWindowLongW(ow,GWL_EXSTYLE,style|WS_EX_TRANSPARENT|WS_EX_NOACTIVATE|WS_EX_TOOLWINDOW)
    rect=wintypes.RECT()
    def tick():
        if observer.closed or STOP.exists():root.destroy();return
        if u.GetForegroundWindow()!=hwnd or not u.GetWindowRect(hwnd,ctypes.byref(rect)) or u.IsIconic(hwnd):
            root.withdraw()
        else:
            w=rect.right-rect.left;h=rect.bottom-rect.top
            root.geometry(f"{w}x{h}+{rect.left}+{rect.top}")
            # Show only without activating. No mouse/key handling is attached.
            u.ShowWindow(ow,4)
            with observer.lock:d=observer.latest.copy()
            canvas.delete("all")
            for x,y in d.get("points",[]):
                cx=x*w;cy=y*h;canvas.create_oval(cx-2,cy-2,cx+2,cy+2,outline="#70f1dc",width=1)
            label=f"{d.get('state','WAIT')} | KP {d.get('count',0)} | {d.get('processing_ms',0)} ms | {d.get('sample_fps',0)} Hz"
            canvas.create_text(16,h-28,text=label,anchor="w",fill="#70f1dc",font=("Consolas",12,"bold"))
            pose=d.get("pose")
            if pose:canvas.create_text(16,h-50,text="REL T "+str(pose["translation_unit"])+" (not m)",anchor="w",fill="#f6cf78",font=("Consolas",11))
        root.after(200,tick)
    root.after(200,tick);root.mainloop()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seconds",type=int,default=6);p.add_argument("--overlay",action="store_true");a=p.parse_args()
    if not 1<=a.seconds<=300:raise ValueError("bounded observation")
    if STOP.exists():raise RuntimeError("stop flag set; remove it explicitly to resume")
    hwnd,_=window();o=Observer(hwnd);cap,ctrl=o.start()
    try:
        if a.overlay:
            timer=threading.Timer(a.seconds,lambda:setattr(o,"closed",True));timer.daemon=True;timer.start();overlay(hwnd,o)
        else:
            deadline=time.monotonic()+a.seconds
            while not o.closed and time.monotonic()<deadline:time.sleep(.1)
    finally:
        ctrl.stop();ctrl.wait()
    with o.lock:d=o.latest.copy()
    d.pop("points",None);print(json.dumps({"samples":o.count,"last":d,"input_sent":False,"overlay_mode":a.overlay}))
