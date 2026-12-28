"""Read-only observer and non-activating local overlay.
No hooks, injection, input or desktop-wide capture. Exact game HWND only.
Raw frames stay in memory; overlay hidden unless game is foreground.
"""
import argparse,threading,time,json,ctypes
from collections import deque
from overlay_layout import label as display_label,header as display_header,label_position
from pathlib import Path
import numpy as np,cv2
from PIL import Image
from live_replay import window
from continuous_motion import step_flow
from scan_3d import correspond,reconstruct
from recovery import Recovery
from semantic_perception import SemanticWorker
cv2.setNumThreads(1)
ROOT=Path(__file__).parent/"training-runs"
STATUS=ROOT/"vision-status.json"
STOP=ROOT/"overlay-stop.flag"
def audit_tiles(w,h):
    # Small unique test checker, only shown with explicit isolation audit.
    x0=int(w*.035);y0=int(h*.73);cell=max(5,int(min(w,h)*.018))
    colors=[(255,0,211),(17,241,78),(32,97,255),(255,217,19)]
    return [(x0+c*cell,y0+r*cell,x0+(c+1)*cell,y0+(r+1)*cell,colors[(r*3+c*5+r*c)%4]) for r in range(4) for c in range(4)]
def audit_marker_present(rgb):
    h,w=rgb.shape[:2];matches=0
    for x,y,X,Y,color in audit_tiles(w,h):
        c=rgb[(y+Y)//2,(x+X)//2].astype(int)
        matches+=bool(np.max(np.abs(c-np.asarray(color)))<=18)
    return matches>=14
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
    def __init__(self,hwnd,semantic=False,atlas=None,sign_registry=None,fast_detector=False,local_only=False,ad_filter=True):
        if local_only and (semantic or atlas or sign_registry):raise ValueError("public local-only mode disables semantic, atlas and registry")
        self.local_only=local_only;self.ad_filter=ad_filter;self.structure={"lines":[],"vanishing":None};self.last_structure=0.;self.structure_ms=None
        self.hwnd=hwnd;self.lock=threading.Lock();self.depth_packet=None;self.latest={"state":"WAIT","points":[]};self.prev=None;self.key=None;self.last=0;self.last_pose=0;self.rate=15;self.next_due=0.;self.recovery=Recovery();self.count=0;self.last_write=0;self.closed=False;self.semantic=SemanticWorker(infer=lambda rgb:__import__("semantic_perception").inspect(rgb,verified_sign=sign_registry.verify if sign_registry else None,exclude_hud=True,include_masks=True)) if semantic else None;self.revision=0;self.size=None;self.stable=0;self.atlas=atlas;self.last_atlas=0;self.atlas_state="WAIT" if atlas else "OFF";self.audit_active=False;self.audit_count=0;self.audit_leaks=0;self.audit_ui={};self.audit_times=[];self.sign_registry=sign_registry;self.sign_boxes=[];self.sign_ref=None;self.sign_rev=-1;self.last_sign=0;self.last_fallback=0;self.sample_times=deque(maxlen=30);self.ewma_ms=15.;self.fast=None;self.landmark_worker=None;self.atlas_worker=None
        from perception_workers import LandmarkWorker,AtlasWorker
        if sign_registry:self.landmark_worker=LandmarkWorker(sign_registry)
        if atlas:self.atlas_worker=AtlasWorker(atlas)
        if fast_detector:
            from fast_detector import FastDetector,FastWorker
            self.fast=FastWorker(FastDetector())
    def process(self,frame):
        now=time.monotonic()
        if self.local_only and ctypes.windll.user32.GetForegroundWindow()!=self.hwnd:
            self.prev=None;self.key=None;self.revision+=1;self.stable=0
            with self.lock:self.latest={"state":"PAUSED","points":[]}
            return
        if now+.002<self.next_due:return
        self.next_due=max(now-1/self.rate,self.next_due)+1/self.rate if self.next_due else now+1/self.rate
        if self.next_due<now:self.next_due=now+1/self.rate
        self.last=now;t0=time.perf_counter()
        rgb=frame.frame_buffer[:,:,:3][:,:,::-1].copy()
        if self.audit_active:
            self.audit_count+=1
            self.audit_leaks+=int(audit_marker_present(rgb))
        a=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_RGB2GRAY),(320,240),interpolation=cv2.INTER_AREA).astype(np.float32)/255
        size=(rgb.shape[1],rgb.shape[0])
        if size!=self.size:self.revision+=1;self.size=size;self.prev=None;self.key=None;self.stable=0
        pts=features(a) if a.std()>.025 else []
        f=step_flow(self.prev,a) if self.prev is not None and len(pts)>=20 else None
        valid=len(pts)>=20 and (self.prev is None or f is not None)
        motion=bool(f and(abs(f[0])>.8 or abs(f[1])>.8))
        self.rate=(30 if self.ewma_ms<22 else 15) if motion else (20 if self.local_only and not self.ad_filter and self.ewma_ms<20 else 15)
        self.stable=self.stable+1 if valid and not motion else 0
        if now-self.last_structure>=(.10 if motion else .25):
            from structural_lines import detect_structure
            st=time.perf_counter();self.structure=detect_structure(a) if valid else {"lines":[],"vanishing":None};self.structure_ms=round((time.perf_counter()-st)*1000,2);self.last_structure=now
        boxes=[];semantic_state="disabled"
        if self.semantic:
            if self.stable>=3:self.semantic.submit(rgb,a,self.count,self.revision)
            boxes,semantic_state=self.semantic.current(a,self.revision)
            if not valid or (motion and semantic_state!="tracked_hint"):boxes=[];semantic_state="moving" if valid else "lost"

        # Advertisement classifications stay as ephemeral exclusion masks; never draw/read them.
        from semantic_perception import overlap
        ad_masks=[b["box"] for b in boxes if b.get("kind")=="advertisement"] if self.ad_filter else []
        if self.ad_filter:boxes=[b for b in boxes if b.get("kind")!="advertisement"]
        fast_ms=None
        if self.fast and valid:
            self.fast.submit(rgb,a,self.revision);fast_boxes,fast_ms=self.fast.current(a,self.revision)
            for b in fast_boxes:
                if any(overlap(b["box"],mask) for mask in ad_masks):continue
                boxes=[x for x in boxes if not(x["kind"]==b["kind"] and overlap(x["box"],b["box"]))]
                boxes.append(b)
        # CPU detection, mapping and semantics are latest-only async; WGC never waits.
        known=[];sign_ms=None;atlas_ms=None
        if self.landmark_worker and valid:
            self.landmark_worker.submit(rgb,a,self.count,self.revision);known,sign_ms=self.landmark_worker.current(a,self.revision)
        if known:
            boxes=[b for b in boxes if not any(overlap(b["box"],k["box"]) and b["kind"] not in ("avatar","unknown") for k in known)]+known
        state=self.recovery.update(now,valid=valid,world_loading=a.std()<=.025)
        if self.atlas_worker:
            self.atlas_state,atlas_ms=self.atlas_worker.update(a,valid and state["state"]=="TRACK",self.count,self.revision,now)
        pose=None
        if valid and motion and self.key is not None and now-self.last_pose>=.8:
            self.last_pose=now;pose=pose_estimate(self.key,a)
            self.key=a.copy()
        elif self.key is None or not valid:self.key=a.copy() if valid else None
        if valid:self.prev=a
        else:self.prev=None
        self.sample_times.append(now)
        actual_fps=(len(self.sample_times)-1)/max(.001,self.sample_times[-1]-self.sample_times[0]) if len(self.sample_times)>1 else 0.
        elapsed=(time.perf_counter()-t0)*1000;self.ewma_ms=.85*self.ewma_ms+.15*elapsed
        data={"state":state["state"],"points":pts,"count":len(pts),"flow_px":list(f[:2]) if f else None,
            "track_inliers":f[2] if f else 0,"sample_fps":self.rate,"actual_fps":round(actual_fps,2),"ocr_enabled":bool(self.sign_registry and self.sign_registry.rows),"fast_ms":fast_ms,"sign_ms":sign_ms,"atlas_ms":atlas_ms,"pose":pose,"metric":False,"captured_window_only":True,
            "structure":self.structure,"structure_ms":self.structure_ms,"processing_ms":round(elapsed,3),"updated":time.time(),"frame_id":self.count,"viewport_revision":self.revision,"viewport":list(self.size),"detections":boxes,"semantic_state":semantic_state,"atlas_state":self.atlas_state,"known_sign_count":sum(k.get("kind")=="navigation_sign" for k in known),"known_object_count":sum(k.get("kind")!="navigation_sign" for k in known),"audit_samples":self.audit_count,"audit_marker_leaks":self.audit_leaks}
        if not self.local_only and now-self.last_write>=.5:
            ROOT.mkdir(exist_ok=True)
            tmp=STATUS.with_suffix(".tmp")
            try:tmp.write_text(json.dumps(data),encoding="utf-8");tmp.replace(STATUS);self.last_write=now
            except OSError:pass
        with self.lock:self.latest=data
        self.count+=1
    def start(self):
        from windows_capture import WindowsCapture
        cap=WindowsCapture(window_hwnd=self.hwnd,cursor_capture=False,draw_border=True,secondary_window=False,minimum_update_interval=33)
        @cap.event
        def on_frame_arrived(frame,control):
            if STOP.exists() or (ROOT/"agent-stop.flag").exists():self.closed=True;control.stop();return
            try:self.process(frame)
            except Exception:self.closed=True;control.stop()
        @cap.event
        def on_closed():self.closed=True
        return cap,cap.start_free_threaded()
def overlay(hwnd,observer,audit=False):
    import tkinter as tk
    from ctypes import wintypes
    u=ctypes.windll.user32
    root=tk.Tk();root.title("VRC Perception Overlay");root.withdraw();root.overrideredirect(True)
    root.configure(bg="#010101");root.wm_attributes("-transparentcolor","#010101");root.wm_attributes("-topmost",True)
    canvas=tk.Canvas(root,background="#010101",highlightthickness=0);canvas.pack(fill="both",expand=True)
    root.update_idletasks();ow=u.GetParent(root.winfo_id()) or root.winfo_id()
    GWL_EXSTYLE=-20;WS_EX_TRANSPARENT=0x20;WS_EX_NOACTIVATE=0x08000000;WS_EX_TOOLWINDOW=0x80
    style=u.GetWindowLongW(ow,GWL_EXSTYLE)
    u.SetWindowLongW(ow,GWL_EXSTYLE,style|WS_EX_TRANSPARENT|WS_EX_NOACTIVATE|WS_EX_TOOLWINDOW)
    rect=wintypes.RECT();bounds=wintypes.RECT()
    dwm=ctypes.windll.dwmapi
    mapped=False
    last_geometry=None
    displayed_frame=None
    cached_fonts=None
    def tick():
        nonlocal mapped,last_geometry,displayed_frame,cached_fonts
        if observer.closed or STOP.exists():root.destroy();return
        if u.GetForegroundWindow()!=hwnd or not u.GetWindowRect(hwnd,ctypes.byref(rect)) or u.IsIconic(hwnd):
            root.withdraw();mapped=False;observer.audit_active=False;displayed_frame=None
        else:
            # WGC uses visible compositor bounds; fall back only when dimensions agree.
            if dwm.DwmGetWindowAttribute(hwnd,9,ctypes.byref(bounds),ctypes.sizeof(bounds))==0:rect.left,rect.top,rect.right,rect.bottom=bounds.left,bounds.top,bounds.right,bounds.bottom
            w=rect.right-rect.left;h=rect.bottom-rect.top
            geometry=(w,h,rect.left,rect.top)
            geometry_changed=geometry!=last_geometry or not mapped
            if geometry_changed:
                root.geometry(f"{w}x{h}+{rect.left}+{rect.top}");last_geometry=geometry
                if not mapped:root.deiconify();mapped=True
                root.update_idletasks()
                u.SetWindowPos(ow,-1,rect.left,rect.top,w,h,0x0010|0x0040)
                import tkinter.font as tkfont
                cached_fonts=(tkfont.Font(family="Meiryo",size=max(11,int(h*.018)),weight="bold"),tkfont.Font(family="Consolas",size=max(10,int(h*.014))))
            with observer.lock:
                d=observer.latest.copy();depth_packet=observer.depth_packet
            # In-process verified depth producer only. No synthetic demo, LAN input, or file feed.
            depth_items=[]
            if depth_packet is not None:
                from depth_overlay import primitives
                from connection_state import current
                depth_items=primitives(depth_packet,frame_id=d.get("frame_id"),epoch=current()["epoch"],
                    viewport=d.get("viewport",()),now=time.monotonic())
            fid=(d.get("frame_id"),depth_packet.stamp if depth_items else None)
            if not audit and displayed_frame==fid and time.time()-d.get("updated",0)<=1.0:
                root.after(33,tick);return
            displayed_frame=fid
            canvas.delete("all");observer.audit_active=False
            vw,vh=d.get("viewport",(0,0))
            if not vw or not vh or abs((w/max(1,h))/(vw/vh)-1)>.035:
                canvas.create_text(16,20,text="VIEWPORT CHANGED / WAIT",anchor="w",fill="#ffbc72");root.after(100,tick);return
            if time.time()-d.get("updated",0)>1.0:
                canvas.create_text(16,20,text="STALE / WAIT",anchor="w",fill="#ffbc72");root.after(100,tick);return
            if depth_items:
                from depth_overlay import draw
                draw(canvas,depth_items,w,h)
            font,smallfont=cached_fonts
            for item in d.get("detections",[]):
                spec=display_label(item)
                if spec is None:continue
                text,color=spec;x,y,X,Y=item["box"];x*=w;y*=h;X*=w;Y*=h
                canvas.create_rectangle(x,y,X,Y,outline=color,width=max(2,int(h*.004)),dash=(5,3) if item.get("kind")=="unknown" else ())
                tw=font.measure(text);th=font.metrics("linespace");lx,ly=label_position(x,y,X,Y,w,h,tw,th)
                canvas.create_rectangle(lx,ly,lx+tw+10,ly+th+6,fill=color,outline=color)
                canvas.create_text(lx+5,ly+2,text=text,anchor="nw",fill="#081018",font=font)
            for x,y in d.get("points",[]):
                cx=x*w;cy=y*h;canvas.create_oval(cx-1.5,cy-1.5,cx+1.5,cy+1.5,outline="#70f1dc",width=1)
            st=d.get("structure",{})
            for x,y,X,Y,k in st.get("lines",[]):
                color={"horizontal":"#ffc66d","vertical":"#9aaaff","converging":"#48cfe0"}.get(k,"#48cfe0")
                canvas.create_line(x*w,y*h,X*w,Y*h,fill=color,width=1)
            vp=st.get("vanishing")
            if vp:
                vx,vy=vp["x"]*w,vp["y"]*h;canvas.create_oval(vx-8,vy-8,vx+8,vy+8,outline="#ffcf6a",width=2);canvas.create_text(vx+10,vy,text="VP HINT",anchor="w",fill="#ffcf6a",font=smallfont)
            head=display_header(d.get("actual_fps",0),d.get("ocr_enabled",False),d.get("semantic_state"),d.get("atlas_state","OFF"),observer.ad_filter)
            if observer.local_only:head+=" | LOCAL ONLY"
            tw=font.measure(head);th=font.metrics("linespace")
            canvas.create_rectangle(12,36,min(w-4,tw+38),th+54,fill="#111827",outline="#111827")
            canvas.create_oval(22,46,32,56,fill="#00e5ff",outline="")
            canvas.create_text(40,40,text=head,anchor="nw",fill="#ffffff",font=font)
            status=f"{d.get('state','WAIT')} | SEM {d.get('semantic_state','disabled')} | KP {d.get('count',0)} | {d.get('processing_ms',0)} ms | FAST {d.get('fast_ms') or 'OFF'} ms | LINE {d.get('structure_ms') or 'OFF'} ms"
            canvas.create_rectangle(12,h-31,min(w-4,smallfont.measure(status)+26),h-8,fill="#111827",outline="")
            canvas.create_text(18,h-28,text=status,anchor="nw",fill="#70f1dc",font=smallfont)
            if audit:
                for x,y,X,Y,color in audit_tiles(w,h):
                    c="#%02x%02x%02x"%color;canvas.create_rectangle(x,y,X,Y,fill=c,outline=c,width=0)
                root.update_idletasks()
                x,y,X,Y,_=audit_tiles(w,h)[0]
                pt=wintypes.POINT(rect.left+(x+X)//2,rect.top+(y+Y)//2)
                u.WindowFromPoint.restype=wintypes.HWND;u.WindowFromPoint.argtypes=[wintypes.POINT]
                hit=u.WindowFromPoint(pt);u.GetAncestor.restype=wintypes.HWND;u.GetAncestor.argtypes=[wintypes.HWND,wintypes.UINT]
                foreground=u.GetForegroundWindow()==hwnd
                shown=bool(u.IsWindowVisible(ow) and root.winfo_ismapped())
                observer.audit_ui={"overlay_visible_flag":shown,"game_foreground":foreground,"hit_game":bool(hit and (hit==hwnd or u.GetAncestor(hit,2)==hwnd)),"geometry":[w,h],"capture_geometry":[vw,vh],"no_activate_style":bool(u.GetWindowLongW(ow,GWL_EXSTYLE)&WS_EX_NOACTIVATE),"click_through_style":bool(u.GetWindowLongW(ow,GWL_EXSTYLE)&WS_EX_TRANSPARENT)}
                observer.audit_active=bool(shown and foreground)
            pose=d.get("pose")
            if pose:canvas.create_text(16,h-50,text="REL T "+str(pose["translation_unit"])+" (not m)",anchor="w",fill="#f6cf78",font=("Consolas",11))
        root.after(33,tick)
    root.after(100,tick);root.mainloop()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seconds",type=int,default=6);p.add_argument("--overlay",action="store_true");p.add_argument("--audit-isolation",action="store_true",help="temporary visual checker test");p.add_argument("--fast-detector",action="store_true",help="Optional local CPU detector");p.add_argument("--semantic",action="store_true",help="Use only an already-running local VLM; no startup");p.add_argument("--atlas-world",help="Explicit exact private world key; no cross-world lookup");p.add_argument("--no-ad-filter",action="store_true");p.add_argument("--local-display-only",action="store_true");p.add_argument("--until-game-exit",action="store_true");a=p.parse_args()
    if a.local_display_only and (a.semantic or a.atlas_world or a.audit_isolation):p.error("local display only excludes VLM, atlas, audit")
    if a.until_game_exit and not(a.overlay and a.local_display_only):p.error("continuous mode requires local display only")
    if not 1<=a.seconds<=300:raise ValueError("bounded observation")
    if STOP.exists():raise RuntimeError("stop flag set; remove it explicitly to resume")
    atlas=None;sign_registry=None
    if a.atlas_world:
        from visual_atlas import load_atlases
        atlas=load_atlases().get(a.atlas_world)
        if atlas is None:raise ValueError("no recorded map for exact world key")
        from sign_registry import SignRegistry
        sign_registry=SignRegistry(a.atlas_world)
    hwnd,_=window();o=Observer(hwnd,semantic=a.semantic,atlas=atlas,sign_registry=sign_registry,fast_detector=a.fast_detector,local_only=a.local_display_only,ad_filter=not a.no_ad_filter);cap,ctrl=o.start()
    try:
        if a.overlay:
            if not a.until_game_exit:
                timer=threading.Timer(a.seconds,lambda:setattr(o,"closed",True));timer.daemon=True;timer.start()
            overlay(hwnd,o,audit=a.audit_isolation)
        else:
            deadline=time.monotonic()+a.seconds
            while not o.closed and time.monotonic()<deadline:time.sleep(.1)
    finally:
        ctrl.stop();ctrl.wait()
    if a.local_display_only:
        print(json.dumps({"samples":o.count,"input_sent":False,"local_only":True,"status_saved":False}));raise SystemExit(0)
    with o.lock:d=o.latest.copy()
    d.pop("points",None);d.pop("detections",None);print(json.dumps({"samples":o.count,"last":d,"input_sent":False,"overlay_mode":a.overlay,"isolation_audit":o.audit_ui,"marker_samples":o.audit_count,"marker_leaks":o.audit_leaks}))
