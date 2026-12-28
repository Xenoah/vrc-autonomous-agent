"""Screen-aligned depth primitives; only fresh verified live depth may be displayed.
Synthetic data is intentionally rejected by the in-game gate.
Tk color-key overlays use stipple (25% coverage), not opaque fill.
"""
from dataclasses import dataclass
import numpy as np,math
def color(z):
    # Near red -> far blue. Fixed metric scale (0.15 - 5 m).
    import colorsys
    h=max(0.,min(1.,(float(z)-.15)/4.85))*2/3
    rgb=tuple(round(x*255) for x in colorsys.hsv_to_rgb(h,.8,1.))
    return "#%02x%02x%02x"%rgb

@dataclass(frozen=True)
class Packet:
    depth:np.ndarray
    confirmed:np.ndarray
    frame_id:int
    epoch:str
    viewport:tuple
    stamp:float
    source:str
    calibrated_and_screen_aligned:bool=False

def primitives(p,*,frame_id,epoch,viewport,now,stride=12):
    if not isinstance(p,Packet) or p.source!="verified_live_depth" or p.calibrated_and_screen_aligned is not True:return []
    if (p.frame_id!=frame_id or p.epoch!=epoch or not epoch or tuple(viewport)!=tuple(p.viewport)
        or not math.isfinite(now) or not math.isfinite(p.stamp) or not 0<=now-p.stamp<=.20):return []
    if (p.depth.ndim!=2 or p.confirmed.shape!=p.depth.shape or p.confirmed.dtype!=bool
        or p.depth.shape[0]<16 or p.depth.shape[1]<16 or not 4<=stride<=32):return []
    h,w=p.depth.shape
    if len(viewport)!=2 or min(viewport)<=0 or abs((w/h)/(viewport[0]/viewport[1])-1)>.015:return []
    cells=[]
    for y in range(0,h-stride,stride):
        for x in range(0,w-stride,stride):
            z=p.depth[y:y+stride+1,x:x+stride+1]
            ok=p.confirmed[y:y+stride+1,x:x+stride+1]
            if not ok.all() or not np.isfinite(z).all() or z.min()<.15 or z.max()>20 or z.max()-z.min()>.045+.06*z.min():continue
            q=(x/(w-1),y/(h-1),(x+stride)/(w-1),(y+stride)/(h-1))
            cells.append((*q,color(np.median(z))))
    return cells

def draw(canvas,items,w,h):
    for x,y,X,Y,c in items:
        # Stipple gives thin color on a color-keyed non-activating overlay.
        canvas.create_rectangle(x*w,y*h,X*w,Y*h,fill=c,stipple="gray25",outline=c,width=1)
