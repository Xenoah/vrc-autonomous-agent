"""Teacher-calibrated fixed HUD state, robust to scene/central content changes.
Only color statistics on the known Esc icon are persisted, not screenshots.
"""
import numpy as np,cv2,time,threading,json,hashlib
from pathlib import Path
ROOT=Path(__file__).parent/"training-runs"
ROLE=ROOT/"teacher-hud-role.json"
def signature(rgb):
    if rgb.ndim!=3 or rgb.shape[2]!=3 or min(rgb.shape[:2])<200:raise ValueError("bad frame")
    h,w=rgb.shape[:2]
    roi=rgb[int(h*.065):int(h*.142),int(w*.017):int(w*.07)]
    hsv=cv2.cvtColor(roi,cv2.COLOR_RGB2HSV);H,S,V=cv2.split(hsv)
    green=(H>=36)&(H<=102)&(S>=100)&(V>=95);white=(S<60)&(V>=145)
    # Coarse occupancy plus proportions, not an image or OCR.
    out=[float(green.mean()),float(white.mean()),float((V<65).mean())]
    for ys in np.array_split(np.arange(roi.shape[0]),3):
        for xs in np.array_split(np.arange(roi.shape[1]),2):
            ix=np.ix_(ys,xs);out += [float(green[ix].mean()),float(white[ix].mean())]
    return np.asarray(out,dtype=float)
def role_classify(sig,g,m):
    x=np.asarray(sig);g=np.asarray(g);m=np.asarray(m)
    if any(v.shape!=(15,) or not np.isfinite(v).all() for v in (x,g,m)):return "unknown"
    sep=float(np.mean(np.abs(g-m)))
    # Both state references must actually contain the Esc icon and be distinct.
    if sep<.035 or g[0]+g[1]<.035 or m[0]+m[1]<.035 or x[0]+x[1]<.035:return "unknown"
    dg=float(np.mean(np.abs(x-g)));dm=float(np.mean(np.abs(x-m)))
    if min(dg,dm)>max(.035,sep*.65) or abs(dg-dm)<max(.015,sep*.25):return "unknown"
    return "gameplay" if dg<dm else "quick_menu"
def capture(count=4,timeout=3):
    from live_replay import window
    from windows_capture import WindowsCapture
    hwnd,pid=window();done=threading.Event();samples=[];dims=[];err=[]
    c=WindowsCapture(window_hwnd=hwnd,cursor_capture=False,draw_border=True,secondary_window=False)
    @c.event
    def on_frame_arrived(frame,control):
        try:
            rgb=frame.frame_buffer[:,:,:3][:,:,::-1].copy()
            samples.append(signature(rgb));dims.append((rgb.shape[1],rgb.shape[0]))
            if len(samples)>=count:done.set();control.stop()
        except Exception as e:err.append(type(e).__name__);done.set();control.stop()
    @c.event
    def on_closed():done.set()
    ctrl=c.start_free_threaded()
    try:done.wait(timeout)
    finally:ctrl.stop();ctrl.wait()
    if err or len(samples)<count or len(set(dims))!=1 or max(float(np.mean(np.abs(x-samples[0]))) for x in samples)>.035:raise RuntimeError("HUD role capture unstable")
    return np.median(np.stack(samples),axis=0),dims[0],pid
def record(world,role,path=ROLE):
    if role not in ("gameplay","quick_menu") or not world:raise ValueError("teacher role required")
    from connection_state import current as connection
    link=connection()
    if link["state"]!="IN_WORLD" or not link["epoch"]:raise RuntimeError("world connection not established")
    s,dims,pid=capture();world_id=hashlib.sha256(world.encode()).hexdigest()
    try:
        d=json.loads(path.read_text(encoding="utf-8"))
        if d.get("world")!=world_id or d.get("pid")!=pid or d.get("epoch")!=link["epoch"] or tuple(d.get("dims",[]))!=dims or not 0<=time.time()-d.get("updated",0)<=600:d={}
    except (OSError,ValueError,TypeError):d={}
    d.update({"world":world_id,"pid":pid,"epoch":link["epoch"],"dims":list(dims),"updated":time.time(),role:s.tolist()})
    complete="gameplay" in d and "quick_menu" in d
    if complete and (role_classify(d["gameplay"],d["gameplay"],d["quick_menu"])!="gameplay" or role_classify(d["quick_menu"],d["gameplay"],d["quick_menu"])!="quick_menu"):raise RuntimeError("teacher HUD states not distinct")
    path.parent.mkdir(exist_ok=True);tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(d),encoding="utf-8");tmp.replace(path)
    return {"role":role,"complete":complete,"green_fraction":round(s[0],4),"white_fraction":round(s[1],4),"input_sent":False}
def current(world,path=ROLE):
    d=json.loads(path.read_text(encoding="utf-8"))
    from connection_state import current as connection
    link=connection()
    if link["state"]!="IN_WORLD" or not link["epoch"]:return "unknown"
    s,dims,pid=capture()
    if d.get("epoch")!=link["epoch"] or d.get("world")!=hashlib.sha256(world.encode()).hexdigest() or d.get("pid")!=pid or tuple(d.get("dims",[]))!=dims or not 0<=time.time()-d.get("updated",0)<=600 or "gameplay" not in d or "quick_menu" not in d:return "unknown"
    return role_classify(s,d["gameplay"],d["quick_menu"])
def drill(world,cycles=2):
    """Bounded menu-only private curriculum. Zero movement; halt on role uncertainty."""
    import socket,uuid
    from agent_supervisor import game_status,STOP,Lease
    from live_replay import menu_once,append
    if not 1<=cycles<=4:raise ValueError("bounded cycles")
    rows=[]
    with Lease():
        for _ in range(cycles*2):
            if STOP.exists() or not all(game_status().values()):break
            before=current(world)
            if before=="unknown":break
            pred="quick_menu" if before=="gameplay" else "gameplay"
            if STOP.exists() or not all(game_status().values()):break
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:menu_once(lambda p:sock.sendto(p,("127.0.0.1",9000)))
            time.sleep(.25)
            try:after=current(world)
            except Exception:after="unknown"
            grade="matched" if pred==after else "unverified" if after=="unknown" else "mismatch"
            row={"source":"tool_live","observer":"wgc_hud_role","id":uuid.uuid4().hex,"action":"osc_quick_menu_toggle","before":before,"predicted":pred,"actual":after,"grade":grade,"capture_before_after":True,"input_sent":True,"live_motion":False,"metric_position":False,"record":"observer_verdict"}
            append(row);rows.append(row)
            if grade!="matched":break
    return {"attempts":len(rows),"matched":sum(x["grade"]=="matched" for x in rows),"last":rows[-1]["actual"] if rows else "unknown","motion":False}
if __name__=="__main__":
    import argparse
    from agent_supervisor import STOP,Lease
    p=argparse.ArgumentParser();p.add_argument("--world",required=True);p.add_argument("--role",choices=("gameplay","quick_menu","check","drill"),required=True);p.add_argument("--teacher-confirmed",action="store_true");p.add_argument("--private-solo",action="store_true");p.add_argument("--cycles",type=int,default=2);a=p.parse_args()
    if STOP.exists() or not a.teacher_confirmed:p.error("fresh teacher confirmation required")
    if a.role=="drill":
        if not a.private_solo:p.error("confirmed private solo required")
        print(json.dumps(drill(a.world,a.cycles)))
    else:
        with Lease():
            print(json.dumps(record(a.world,a.role) if a.role!="check" else {"observed_role":current(a.world),"input_sent":False}))
