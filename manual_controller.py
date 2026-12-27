"""One directly supervised OSC controller input, no autonomous route or data capture.
Requires fresh visual observation; never records or transmits third-party data.
"""
import argparse,socket,threading,time,json
from agent_supervisor import Lease,STOP,game_status
from connection_state import current
from continuous_motion import movement_packet
from live_replay import window,digital_look_packet,menu_once

def manual(action,seconds,confirmed,guard=False):
    if not confirmed or STOP.exists():raise RuntimeError('fresh direct supervision required')
    if action not in ('forward','backward','left','right','look_left','look_right','menu'):raise ValueError('single allowed input')
    if guard and action!="forward":raise ValueError("continuous observation only on forward")
    if not .05<=seconds<=(2.5 if guard else .7 if action.startswith("look_") or action=="menu" else 1.25):raise ValueError('bounded duration')
    link=current();epoch=link.get('epoch');hwnd,pid=window()
    def allowed():
        s=current();return not STOP.exists() and bool(epoch) and s['state']=='IN_WORLD' and s['epoch']==epoch and window()==(hwnd,pid) and all(game_status().values())
    if not allowed():raise RuntimeError('connection or foreground unavailable')
    with Lease(),socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        def send(p):sock.sendto(p,('127.0.0.1',9000))
        if action=='menu':menu_once(send);return {'action':action,'input_sent':True,'state_recorded':False}
        def packet(v):return digital_look_packet(action[5:],v) if action.startswith('look_') else movement_packet(action,v)
        def neutral():
            with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
                for _ in range(4):s.sendto(packet(0),('127.0.0.1',9000));time.sleep(.025)
        watchdog=threading.Timer(seconds+.08,neutral);watchdog.daemon=True
        neutral()
        if not allowed():raise RuntimeError('handoff lost before input')
        monitor=None
        if guard:monitor=MotionGuard(hwnd);monitor.start()
        if monitor and not allowed():monitor.close();raise RuntimeError("handoff lost during capture setup")
        watchdog.start();started=time.monotonic();interrupted=False
        try:
            send(packet(1))
            while time.monotonic()-started<seconds:
                import ctypes
                if STOP.exists() or ctypes.windll.user32.GetForegroundWindow()!=hwnd or (monitor and monitor.should_stop(started)):
                    interrupted=True;break
                time.sleep(.035)
        finally:
            neutral();watchdog.cancel()
            if monitor:monitor.close()
        return {'action':action,'input_sent':True,'duration_s':round(min(seconds,time.monotonic()-started),2),'neutral_sent':True,'interrupted':interrupted,'guard_reason':monitor.reason if monitor else None,'state_recorded':False}
class MotionGuard:
    """Transient local observations only; loss or stalled motion cancels this pulse."""
    def __init__(self,hwnd):
        self.hwnd=hwnd;self.last=0.;self.prev=None;self.ready=threading.Event();self.bad=0;self.static=0;self.ctrl=None;self.reason='';self.closed=False
    def start(self):
        import numpy as np,cv2
        from windows_capture import WindowsCapture
        from continuous_motion import step_flow
        cap=WindowsCapture(window_hwnd=self.hwnd,cursor_capture=False,draw_border=True,secondary_window=False,minimum_update_interval=60)
        @cap.event
        def on_frame_arrived(frame,control):
            try:
                rgb=frame.frame_buffer[:,:,:3].copy();a=cv2.resize(cv2.cvtColor(rgb,cv2.COLOR_BGR2GRAY),(320,240),interpolation=cv2.INTER_AREA).astype(np.float32)/255.;now=time.monotonic()
                if self.last and now-self.last<.045:return
                self.last=now
                if self.prev is not None:
                    f=step_flow(self.prev,a);self.bad=self.bad+1 if f is None else 0
                    delta=float(np.mean(np.abs(a[50:210,40:280]-self.prev[50:210,40:280])))
                    self.static=self.static+1 if delta<.0015 else 0
                self.prev=a;self.ready.set()
            except Exception:self.closed=True;self.ready.set();control.stop()
        @cap.event
        def on_closed():self.closed=True;self.ready.set()
        self.cap=cap;self.ctrl=cap.start_free_threaded()
        if not self.ready.wait(2) or self.closed:
            self.close();raise RuntimeError('transient capture unavailable')
        self.bad=self.static=0
    def should_stop(self,start):
        now=time.monotonic()
        if self.closed or now-self.last>.25:self.reason='capture lost';return True
        if now-start>.3 and self.bad>=3:self.reason='feature loss';return True
        if now-start>.5 and self.static>=5:self.reason='movement stalled';return True
        return False
    def close(self):
        if self.ctrl:self.ctrl.stop();self.ctrl.wait()
        self.prev=None
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action');p.add_argument('--seconds',type=float,default=.2);p.add_argument('--fresh-visual-confirmed',action='store_true');p.add_argument('--guarded',action='store_true');a=p.parse_args();print(json.dumps(manual(a.action,a.seconds,a.fresh_visual_confirmed,a.guarded)))