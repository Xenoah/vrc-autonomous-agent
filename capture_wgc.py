"""Visible-border, exact VRChat-window Windows Graphics Capture.
Never falls back to monitor capture, other windows, injection or hidden capture.
Frames are kept in memory and discarded after observation; no screenshots written.
"""
from threading import Event
import time, numpy as np
from live_replay import window,normalize
from PIL import Image
def collect(count=8,timeout=4.0,size=(160,120)):
    if size not in ((160,120),(320,240),(640,480)) or not 1<=count<=60 or not 0<timeout<=10:raise ValueError("bounded capture required")
    from windows_capture import WindowsCapture
    hwnd,pid=window()
    done=Event();images=[];timestamps=[];sizes=[];errors=[]
    capture=WindowsCapture(window_hwnd=hwnd,cursor_capture=False,draw_border=True,secondary_window=False)
    @capture.event
    def on_frame_arrived(frame,control):
        try:
            a=frame.frame_buffer
            rgb=a[:,:,:3][:,:,::-1].copy()
            small=np.asarray(Image.fromarray(rgb).convert("L").resize(size,Image.Resampling.BILINEAR),dtype=np.float32)/255
            if small.std()<.025:raise ValueError("blank frame")
            images.append(small);timestamps.append(time.monotonic());sizes.append((frame.width,frame.height))
            if len(images)>=count:done.set();control.stop()
        except Exception as e:
            errors.append(type(e).__name__);done.set();control.stop()
    @capture.event
    def on_closed():
        done.set()
    t0=time.monotonic()
    control=capture.start_free_threaded()
    try:
        done.wait(timeout)
    finally:
        control.stop();control.wait()
    if errors or len(images)<count:raise RuntimeError(f"WGC incomplete: {len(images)}/{count}, {errors}")
    return images,timestamps,{"frames":len(images),"resolution":sizes[-1],"first_frame_s":round(timestamps[0]-t0,3),
        "fps":round((len(images)-1)/max(.001,timestamps[-1]-timestamps[0]),2),"duration_s":round(time.monotonic()-t0,3),"pixel_std":round(float(images[-1].std()),4),"saved_frames":0}
if __name__=="__main__":
    import json
    _,_,r=collect()
    print(json.dumps(r))
