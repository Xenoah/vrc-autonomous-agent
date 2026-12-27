"""Known navigation-sign features only. No raw images, OCR prose, or model identity."""
from pathlib import Path
import hashlib,json,numpy as np,cv2
from PIL import Image
from visual_atlas import Landmark,quality
ROOT=Path(__file__).parent/"training-runs"
def features(image):
    a=np.asarray(image.convert("L").resize((256,128)),dtype=np.uint8)
    orb=cv2.ORB_create(nfeatures=160,edgeThreshold=6,patchSize=15,fastThreshold=7)
    k,d=orb.detectAndCompute(a,None)
    if d is None or len(k)<16:return None
    p=np.float32([(x.pt[0]/256,x.pt[1]/128) for x in k]);return Landmark("sign",p,d)
class SignRegistry:
    def __init__(self,world,root=ROOT):
        if not world:raise ValueError("exact world key required")
        self.path=Path(root)/("sign-registry-"+hashlib.sha256(world.encode()).hexdigest()[:20]+".npz")
        self.rows=[]
        try:
            with np.load(self.path,allow_pickle=False) as z:
                count=int(z["count"])
                if not 0<=count<=32:raise ValueError("registry limit")
                for i in range(count):
                    p=z[f"p{i}"];d=z[f"d{i}"]
                    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or d.dtype!=np.uint8 or d.shape!=(len(p),32) or not 16<=len(p)<=160:raise ValueError("invalid sign features")
                    self.rows.append(Landmark(str(i),p,d))
        except FileNotFoundError:pass
    def add(self,image,teacher_verified=False):
        if teacher_verified is not True:raise ValueError("teacher must verify a navigation sign, not ad")
        f=features(image)
        if f is None or len(self.rows)>=32:raise ValueError("insufficient sign texture / registry full")
        self.rows.append(f);self.path.parent.mkdir(exist_ok=True)
        arrays={"count":np.array(len(self.rows))}
        for i,k in enumerate(self.rows):arrays[f"p{i}"]=k.p;arrays[f"d{i}"]=k.d
        tmp=self.path.with_suffix(".tmp.npz");np.savez_compressed(tmp,**arrays);tmp.replace(self.path)
    def verify(self,image):
        f=features(image)
        if f is None:return False
        for k in self.rows:
            q=quality(f,k)
            if q and q["inliers"]>=24 and q["coverage"]>=5 and q["ratio"]>=.8:return True
        return False
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--world",required=True);p.add_argument("--box",nargs=4,type=float,required=True)
    for f in ("muse-released","owner-present","private-solo","teacher-verified-navigation-sign"):p.add_argument("--"+f,action="store_true")
    a=p.parse_args();x,y,X,Y=a.box
    if not(a.muse_released and a.owner_present and a.private_solo and a.teacher_verified_navigation_sign and 0<=x<X<=1 and 0<=y<Y<=1):p.error("fresh teacher-confirmed known navigation sign only")
    from agent_supervisor import STOP,Lease
    from capture_wgc import collect
    if STOP.exists():raise RuntimeError("stop latch")
    with Lease():
        frames,_,_=collect(3,size=(640,480))
        img=Image.fromarray(np.uint8(np.clip(np.median(np.stack(frames),axis=0)*255,0,255)))
        crop=img.crop((int(640*x),int(480*y),int(640*X),int(480*Y)))
        r=SignRegistry(a.world);r.add(crop,teacher_verified=True);print(json.dumps({"registered":len(r.rows),"image_saved":False,"input_sent":False}))
