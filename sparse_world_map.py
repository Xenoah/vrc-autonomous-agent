"""Sparse topological keyframe memory. Private local map, no raw image persistence.
Unknown scale is represented as None. No navigation permission is granted by a match.
"""
from dataclasses import dataclass
import numpy as np,cv2,json
cv2.setNumThreads(1)
@dataclass
class Keyframe:
    name:str
    points:np.ndarray
    descriptors:np.ndarray
    position:tuple|None=None
    yaw:float|None=None
class SparseMap:
    def __init__(self,world_key,max_frames=128):
        if not world_key or not 2<=max_frames<=256:raise ValueError("bounded world map")
        self.world_key=world_key;self.max_frames=max_frames;self.frames=[];self.edges=[]
    def features(self,img):
        if img.ndim!=2 or min(img.shape)<100:raise ValueError("grayscale image required")
        h,w=img.shape
        mask=np.full((h,w),255,np.uint8);mask[:int(h*.12)]=0;mask[-int(h*.08):]=0;mask[:int(h*.35),int(w*.68):]=0
        orb=cv2.ORB_create(nfeatures=160,edgeThreshold=10,patchSize=21,fastThreshold=12)
        k,d=orb.detectAndCompute(np.clip(img*255,0,255).astype(np.uint8),mask)
        if d is None or len(k)<16:raise ValueError("insufficient features")
        pp=np.float32([(x.pt[0]/w,x.pt[1]/h) for x in k])
        return pp,d
    def add(self,name,img,position=None,yaw=None,from_name=None,metric_verified=False):
        if len(self.frames)>=self.max_frames or any(k.name==name for k in self.frames):raise ValueError("frame limit/duplicate")
        if position is not None and (not metric_verified or len(position)!=3 or not np.isfinite(position).all()):raise ValueError("metric coordinates need verified telemetry")
        if from_name and not any(k.name==from_name for k in self.frames):raise ValueError("unknown edge")
        p,d=self.features(img)
        self.frames.append(Keyframe(name,p,d,tuple(position) if position is not None else None,yaw if metric_verified else None))
        if from_name:
            # Topological adjacency is not proof that a route is traversable.
            self.edges.append((from_name,name,"observed_only"))
    def locate(self,img):
        p,d=self.features(img)
        candidates=[]
        for k in self.frames:
            good=[]
            for m in cv2.BFMatcher(cv2.NORM_HAMMING).knnMatch(d,k.descriptors,k=2):
                if len(m)==2 and m[0].distance<.75*m[1].distance:good.append(m[0])
            if len(good)<12:continue
            a=np.float32([p[x.queryIdx] for x in good]);b=np.float32([k.points[x.trainIdx] for x in good])
            _,inl=cv2.findHomography(a,b,cv2.RANSAC,.024)
            if inl is None:continue
            count=int(inl.sum())
            if count<12 or count/len(good)<.60:continue
            candidates.append((count,k.name,k.position))
        candidates.sort(reverse=True,key=lambda x:x[0])
        if not candidates or (len(candidates)>1 and candidates[0][0]<candidates[1][0]*1.2):return {"state":"unknown","motion_allowed":False}
        n,name,pos=candidates[0]
        return {"state":"landmark_match","name":name,"inliers":n,"position":pos,"metric":pos is not None,"motion_allowed":False}
    def memory_bytes(self):
        return sum(f.points.nbytes+f.descriptors.nbytes for f in self.frames)

    def save(self,path):
        meta={"world":self.world_key,"max_frames":self.max_frames,"edges":self.edges,"frames":[{"name":k.name,"position":k.position,"yaw":k.yaw} for k in self.frames]}
        arrays={"meta":np.array(json.dumps(meta))}
        for i,k in enumerate(self.frames):arrays[f"p{i}"]=k.points;arrays[f"d{i}"]=k.descriptors
        np.savez_compressed(path,**arrays)
    @classmethod
    def load(cls,path,expected_world):
        with np.load(path,allow_pickle=False) as z:
            m=json.loads(str(z["meta"]))
            if m["world"]!=expected_world or len(m["frames"])>m["max_frames"]:raise ValueError("world mismatch")
            obj=cls(m["world"],m["max_frames"]);obj.edges=m["edges"]
            for i,k in enumerate(m["frames"]):
                p,d=z[f"p{i}"],z[f"d{i}"]
                if p.ndim!=2 or p.shape[1]!=2 or d.shape!=(len(p),32) or len(p)>160:raise ValueError("bad descriptor shape")
                obj.frames.append(Keyframe(k["name"],p,d,tuple(k["position"]) if k["position"] is not None else None,k["yaw"]))
            return obj
