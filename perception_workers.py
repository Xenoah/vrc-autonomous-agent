"""Bounded latest-only asynchronous spatial/SIFT-like ORB workers.
No raw-frame persistence, queue backlog or game input."""
import threading,time,numpy as np
from PIL import Image
from semantic_perception import track_boxes
from sparse_world_map import SparseMap
class Latest:
    def __init__(self,fn,interval):
        self.fn=fn;self.interval=interval;self.busy=False;self.last=-1e9;self.lock=threading.Lock();self.result=None
    def submit(self,*args,frame_id,revision,reference):
        stamp=time.monotonic()
        with self.lock:
            if self.busy or stamp-self.last<self.interval:return False
            self.busy=True;self.last=stamp
        args=tuple(a.copy() if isinstance(a,np.ndarray) else a for a in args);ref=reference.copy()
        def work():
            t=time.perf_counter()
            try:
                result=self.fn(*args)
                with self.lock:self.result=(frame_id,revision,stamp,time.monotonic(),ref,result,round((time.perf_counter()-t)*1000,2))
            except Exception:
                with self.lock:self.result=None
            finally:
                with self.lock:self.busy=False
        threading.Thread(target=work,daemon=True).start();return True
    def read(self):
        with self.lock:return self.result
class LandmarkWorker:
    def __init__(self,registry):
        self.registry=registry;self.last_fallback=-1e9;self.last_id=None;self.tracks={}
        def f(rgb):
            im=Image.fromarray(rgb);r=registry.detect(im)
            if len(r)<len(registry.rows) and time.monotonic()-self.last_fallback>2:
                self.last_fallback=time.monotonic();b=registry.detect(im,budget=4000)
                if len(b)>len(r):r=b
            return r
        self.worker=Latest(f,.7)
    def submit(self,rgb,mono,frame_id,revision):
        return self.worker.submit(rgb,frame_id=frame_id,revision=revision,reference=mono)
    def current(self,mono,revision):
        r=self.worker.read()
        if r is None:return [],None
        fid,rev,stamp,completed,ref,boxes,ms=r;now=time.monotonic()
        if rev!=revision or ref.shape!=mono.shape:
            self.tracks.clear();return [],ms
        if fid!=self.last_id:
            self.last_id=fid
            for d in boxes:self.tracks[d.get("registry_id",0)]=(completed,ref,d)
        out=[]
        for key,(seen,reference,item) in list(self.tracks.items()):
            age=now-seen
            if not 0<=age<=1.8:
                self.tracks.pop(key,None);continue
            if float(np.mean(np.abs(mono-reference)))<=.025:
                h,w=mono.shape;x,y,X,Y=item["box"];x,y,X,Y=int(x*w),int(y*h),int(X*w),int(Y*h)
                if X>x and Y>y and float(np.mean(np.abs(mono[y:Y,x:X]-reference[y:Y,x:X])))<=.055:out.append(item)
            elif age<=.8:out.extend(track_boxes(reference,mono,[item]))
        return out,ms
class AtlasWorker:
    def __init__(self,atlas):
        self.atlas=atlas;self.last_id=None;self.status="WAIT"
        def f(mono):
            p,d=SparseMap(atlas.world).features(mono);return atlas.locate(p,d)
        self.worker=Latest(f,.5)
    def update(self,mono,valid,frame_id,revision,now):
        if not valid:
            self.status=self.atlas.confirm({"state":"unknown"},now,revision);self.last_id=None;return self.status,None
        self.worker.submit(mono,frame_id=frame_id,revision=revision,reference=mono);r=self.worker.read()
        if r is None:return self.status,None
        fid,rev,stamp,done,ref,res,ms=r
        if rev!=revision or now-stamp>1.5 or float(np.mean(np.abs(mono-ref)))>.11:
            self.status=self.atlas.confirm({"state":"unknown"},now,revision);self.last_id=fid;return self.status,ms
        if fid!=self.last_id:
            self.last_id=fid;self.status=self.atlas.confirm(res,stamp,rev)
        return self.status,ms
