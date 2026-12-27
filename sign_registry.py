"""Known navigation-sign features only. No raw images, OCR prose, or model identity."""
from pathlib import Path
import hashlib,json,numpy as np,cv2
from PIL import Image
from visual_atlas import Landmark,quality
ROOT=Path(__file__).parent/"training-runs"
def features(image):
    a=np.asarray(image.convert("L"),dtype=np.uint8)
    if min(a.shape)<24:return None
    orb=cv2.ORB_create(nfeatures=160,edgeThreshold=6,patchSize=15,fastThreshold=7)
    k,d=orb.detectAndCompute(a,None)
    if d is None or len(k)<16:return None
    p=np.float32([(x.pt[0]/a.shape[1],x.pt[1]/a.shape[0]) for x in k]);return Landmark("sign",p,d)
class SignRegistry:
    def __init__(self,world,root=ROOT):
        if not world:raise ValueError("exact world key required")
        self.path=Path(root)/("sign-registry-"+hashlib.sha256(world.encode()).hexdigest()[:20]+".npz")
        self.rows=[];self.cues=[];self.kinds=[];self.ocr_labels=[]
        try:
            with np.load(self.path,allow_pickle=False) as z:
                count=int(z["count"])
                if not 0<=count<=32:raise ValueError("registry limit")
                for i in range(count):
                    p=z[f"p{i}"];d=z[f"d{i}"]
                    if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or d.dtype!=np.uint8 or d.shape!=(len(p),32) or not 16<=len(p)<=160:raise ValueError("invalid sign features")
                    self.rows.append(Landmark(str(i),p,d));self.cues.append(json.loads(str(z[f"c{i}"])) if f"c{i}" in z else []);self.kinds.append(str(z[f"k{i}"]) if f"k{i}" in z else "navigation_sign");self.ocr_labels.append(str(z[f"l{i}"]) if f"l{i}" in z else "")
        except FileNotFoundError:pass
    def add(self,image,teacher_verified=False,cues=(),kind="navigation_sign",ocr_label=None):
        if teacher_verified is not True or kind not in ("navigation_sign","vending_machine","door","bench","sofa","object"):raise ValueError("teacher must verify known navigation/physical object, not ad")
        f=features(image)
        if f is None or len(self.rows)>=32:raise ValueError("insufficient sign texture / registry full")
        from semantic_perception import SIGN_PATTERNS,navigation_label
        self.rows.append(f);self.kinds.append(kind);self.cues.append([x for x in cues if x in SIGN_PATTERNS][:5] if kind=="navigation_sign" else []);self.ocr_labels.append((navigation_label([ocr_label]) or "") if kind=="navigation_sign" and ocr_label else "");self.path.parent.mkdir(exist_ok=True)
        arrays={"count":np.array(len(self.rows))}
        for i,k in enumerate(self.rows):arrays[f"p{i}"]=k.p;arrays[f"d{i}"]=k.d;arrays[f"c{i}"]=np.array(json.dumps(self.cues[i]));arrays[f"k{i}"]=np.array(self.kinds[i]);arrays[f"l{i}"]=np.array(self.ocr_labels[i])
        tmp=self.path.with_suffix(".tmp.npz");np.savez_compressed(tmp,**arrays);tmp.replace(self.path)
    def verify(self,image):
        f=features(image)
        if f is None:return False
        for j,k in enumerate(self.rows):
            if self.kinds[j]!="navigation_sign":continue
            q=quality(f,k)
            if q and q["inliers"]>=24 and q["coverage"]>=5 and q["ratio"]>=.8:return True
        return False
    def detect(self,image,budget=2400):
        """Locate only teacher-known signs, not arbitrary text or advertisements."""
        if budget not in (2400,4000):raise ValueError("bounded descriptor budget")
        if not self.rows:return []
        a=np.asarray(image.convert("L").resize((640,480)),dtype=np.uint8)
        orb=cv2.ORB_create(nfeatures=budget,edgeThreshold=6,patchSize=15,fastThreshold=7)
        k,d=orb.detectAndCompute(a,None)
        if d is None or len(k)<16:return []
        pp=np.float32([(x.pt[0]/640,x.pt[1]/480) for x in k]);bf=cv2.BFMatcher(cv2.NORM_HAMMING);out=[]
        for i,row in enumerate(self.rows):
            f={v[0].queryIdx:v[0].trainIdx for v in bf.knnMatch(row.d,d,k=2) if len(v)==2 and v[0].distance<.76*v[1].distance}
            b={v[0].queryIdx:v[0].trainIdx for v in bf.knnMatch(d,row.d,k=2) if len(v)==2 and v[0].distance<.80*v[1].distance}
            pairs=[(u,v) for u,v in f.items() if b.get(v)==u]
            if len(pairs)<14:continue
            x=np.float32([row.p[u] for u,v in pairs]);y=np.float32([pp[v] for u,v in pairs])
            M,mask=cv2.findHomography(x,y,cv2.RANSAC,.007)
            if M is None or mask is None:continue
            m=mask.ravel()!=0
            if int(m.sum())<14 or m.mean()<.7:continue
            cells=len({(min(3,int(a*4)),min(2,int(b*3))) for a,b in x[m]})
            if cells<4:continue
            proj=cv2.perspectiveTransform(x[m,None,:],M)[:,0,:]
            err=float(np.median(np.linalg.norm(proj-y[m],axis=1)))
            if err>.005:continue
            corners=cv2.perspectiveTransform(np.float32([[[0,0]],[[1,0]],[[1,1]],[[0,1]]]),M)[:,0,:]
            if not np.isfinite(corners).all() or np.any(corners<0) or np.any(corners>1) or not cv2.isContourConvex(corners):continue
            area=float(cv2.contourArea(corners))
            if not .001<=area<=.30:continue
            lo=corners.min(0);hi=corners.max(0)
            out.append({"kind":self.kinds[i],"registry_id":i,"box":[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])],"confidence":None,"source":"teacher_registry","inliers":int(m.sum()),"cues":self.cues[i],"ocr_label":self.ocr_labels[i] or None})
        return out
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--world",required=True);p.add_argument("--box",nargs=4,type=float,required=True);p.add_argument("--kind",choices=("navigation_sign","vending_machine","door","bench","sofa","object"),default="navigation_sign");p.add_argument("--teacher-verified-object",action="store_true")
    for f in ("muse-released","owner-present","private-solo","teacher-verified-navigation-sign"):p.add_argument("--"+f,action="store_true")
    a=p.parse_args();x,y,X,Y=a.box
    if not(a.muse_released and a.owner_present and a.private_solo and ((a.kind=="navigation_sign" and a.teacher_verified_navigation_sign) or (a.kind!="navigation_sign" and a.teacher_verified_object)) and 0<=x<X<=1 and 0<=y<Y<=1):p.error("fresh teacher-confirmed known navigation sign only")
    from agent_supervisor import STOP,Lease
    from capture_wgc import collect
    if STOP.exists():raise RuntimeError("stop latch")
    with Lease():
        frames,_,_=collect(3,size=(640,480))
        img=Image.fromarray(np.uint8(np.clip(np.median(np.stack(frames),axis=0)*255,0,255)))
        crop=img.crop((int(640*x),int(480*y),int(640*X),int(480*Y)))
        from semantic_perception import native_ocr,cue,navigation_label
        cues=[];text=None
        if a.kind=="navigation_sign":
            try:
                lines=native_ocr(crop.resize((crop.width*2,crop.height*2)),"en-US");cues=cue(lines);text=navigation_label(lines)
                if not text:
                    lines=native_ocr(crop.resize((crop.width*2,crop.height*2)),"ja");cues=cue(lines);text=navigation_label(lines)
            except Exception:pass
        r=SignRegistry(a.world);r.add(crop,teacher_verified=True,cues=cues,kind=a.kind,ocr_label=text)
        hits=r.detect(img)
        print(json.dumps({"registered":len(r.rows),"known_sign_matches":len(hits),"inliers":max((d["inliers"] for d in hits),default=0),"navigation_cues":cues,"image_saved":False,"input_sent":False}))
