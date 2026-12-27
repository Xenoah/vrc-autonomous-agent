from __future__ import annotations
import base64,io,json,math,re,unicodedata,time,threading
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from core import Brain,local_request,json_obj
ROOT=Path(__file__).resolve().parent
KINDS={"avatar","obstacle","navigation_sign","advertisement","vending_machine","door","bench","object","unknown"}
# Never store OCR prose or names; output a small, explicit navigation vocabulary.
SIGN_PATTERNS={
 "exit":r"(?:EXIT|WAY OUT|\u51fa\u53e3)",
 "entrance":r"(?:ENTRANCE|ENTRY|\u5165\u53e3|\u767b\u5c71\u53e3)",
 "map":r"(?:MAP|YOU ARE HERE|\u6848\u5185\u56f3|\u73fe\u5728\u5730|\u5730\u56f3)",
 "home":r"(?:HOME|\u30db\u30fc\u30e0)",
 "checkpoint":r"(?:CHECKPOINT|CP|\u30c1\u30a7\u30c3\u30af\u30dd\u30a4\u30f3\u30c8)(?:\s*\d{1,2})?",
 "camp":r"(?:BASE CAMP|CAMP|\u30d9\u30fc\u30b9\u30ad\u30e3\u30f3\u30d7|\u30ad\u30e3\u30f3\u30d7)(?:\s*\d{1,2})?",
 "summit":r"(?:SUMMIT|\u5c71\u9802|\u9802\u4e0a)",
 "warning":r"(?:WARNING|CAUTION|DANGER|KEEP OUT|NO ENTRY|\u6ce8\u610f|\u5371\u967a|\u7acb\u5165\u7981\u6b62)",
 "direction":r"(?:LEFT|RIGHT|STRAIGHT|BACK|\u5de6|\u53f3|\u76f4\u9032|\u623b\u308b|[\u2190\u2191\u2192\u2193])",
 "interaction":r"(?:INTERACT|PRESS [EJPR]|WARP|PORTAL|RESPAWN|\u30ef\u30fc\u30d7|\u30ea\u30b9\u30dd\u30fc\u30f3)"
}
AD=re.compile(r"(?:HTTPS?://|WWW\.|[@#]|\b(?:SALE|BUY|SHOP|DISCOUNT|SPONSOR|ADVERT|FOLLOW|SUBSCRIBE|BOOTH)\b|[\u00a5\u5186%]|\u8cfc\u5165|\u5272\u5f15|\u5e83\u544a|\u8ca9\u58f2)",re.I)
def cue(lines):
    # Any commercial text taints the full candidate: discard without speaking or logging.
    txt=[unicodedata.normalize("NFKC",x).upper().strip() for x in lines if isinstance(x,str) and len(x)<=120]
    txt=[re.sub(r"(?<=[\u3040-\u30ff\u3400-\u9fff])\s+(?=[\u3040-\u30ff\u3400-\u9fff])","",x) for x in txt]
    if not txt or any(AD.search(x) for x in txt):return []
    found=[]
    for line in txt:
        line=re.sub(r"\s+"," ",line)
        line=re.sub(r"(?<=[\u3040-\u30ff\u3400-\u9fff])\s+(?=[\u3040-\u30ff\u3400-\u9fff])","",line)
        for kind,pattern in SIGN_PATTERNS.items():
            if re.fullmatch(pattern,line,re.I) and kind not in found:found.append(kind)
    return found
def navigation_label(lines):
    """Visible wayfinding text only; no commercial prose, usernames or URLs."""
    clean=[]
    for x in lines:
        if not isinstance(x,str) or len(x)>80:continue
        x=unicodedata.normalize("NFKC",x).strip().upper()
        x=re.sub(r"(?<=[\u3040-\u30ff\u3400-\u9fff])\s+(?=[\u3040-\u30ff\u3400-\u9fff])","",x)
        clean.append(x)
    if any(AD.search(x) for x in clean):return None
    for x in clean:
        # Directional prefixes and sign-specific suffixes. Never arbitrary text.
        if re.fullmatch(r"(?:[\u4e00-\u9fff\u3040-\u30ff]{1,8}(?:\u53e3|\u99c5|\u5c71\u9802|\u6848\u5185\u56f3)|\u51fa\u53e3|\u5165\u53e3|\u5371\u967a|\u6ce8\u610f|\u73fe\u5728\u5730|EXIT|ENTRANCE|MAP|SUMMIT|CAMP(?: [0-9]{1,2})?|GATE [A-Z0-9]{1,3}|PLATFORM [0-9]{1,2})(?:\s*[\u2190\u2191\u2192\u2193])?",x):
            return x[:24]
    return None
def boxes(raw):
    out=[]
    entries=raw.get("detections",[])
    if not entries:
        # Compact Qwen-native class -> integer boxes schema.
        entries=[]
        for kind in KINDS:
            v=raw.get(kind)
            if isinstance(v,list) and len(v)==4 and all(type(x) is int for x in v):
                entries.append({"kind":kind,"bbox_2d":v,"certainty":"clear"})
            elif isinstance(v,list):
                entries.extend({"kind":kind,"bbox_2d":x,"certainty":"clear"} for x in v[:4] if isinstance(x,list))

    for item in entries[:12] if isinstance(entries,list) else []:
        if isinstance(item,list) and len(item)==6:
            kind,*coords,certainty=item;item={"kind":kind,"bbox_2d":coords,"certainty":certainty}
        if not isinstance(item,dict):continue
        kind=item.get("kind",item.get("label"))
        if kind not in KINDS:continue
        p=item.get("box");c=item.get("confidence");native=False
        if p is None:
            p=item.get("bbox_2d")
            if p is None and all(k in item for k in ("x0","y0","x1","y1")):p=[item[k] for k in ("x0","y0","x1","y1")]
            if not isinstance(p,list) or len(p)!=4 or not all(type(x) is int and 0<=x<=1000 for x in p):continue
            p=[x/1000 for x in p];native=True
        if not isinstance(p,list) or len(p)!=4 or not all(type(x) in (int,float) and math.isfinite(x) for x in p):continue
        x,y,X,Y=map(float,p)
        if not 0<=x<X<=1 or not 0<=y<Y<=1 or (X-x)*(Y-y)<.001:continue
        if native:
            certainty=item.get("certainty")=="clear"
            out.append({"kind":kind if certainty or kind=="advertisement" else "unknown","box":[x,y,X,Y],"confidence":None,"certainty":"clear" if certainty else "uncertain","source":"vlm_hint"})
            continue
        if type(c) not in (int,float) or not math.isfinite(c) or not 0<=c<=1:continue
        if kind=="advertisement":out.append({"kind":kind,"box":[x,y,X,Y],"confidence":float(c)});continue
        if c<.45:continue
        out.append({"kind":kind if c>=.8 else "unknown","box":[x,y,X,Y],"confidence":float(c)})
    return out
def overlap(a,b):
    x,y,X,Y=a;u,v,U,V=b
    i=max(0,min(X,U)-max(x,u))*max(0,min(Y,V)-max(y,v))
    return i>0
def ocr_regions(detections,allow_vlm_candidates=False):
    ads=[x["box"] for x in detections if x["kind"]=="advertisement"]
    return [x for x in detections if x["kind"]=="navigation_sign" and ((allow_vlm_candidates and x.get("certainty")=="clear") or (x.get("source")!="vlm_hint" and x.get("confidence") is not None and x["confidence"]>=.9)) and not any(overlap(x["box"],ad) for ad in ads)][:2]
def native_ocr(image,lang="ja"):
    if lang not in ("ja","en-US"):raise ValueError("language")
    import sys,asyncio
    sys.path.insert(0,str(ROOT/"deps"))
    from winrt.windows.graphics.imaging import SoftwareBitmap,BitmapPixelFormat,BitmapAlphaMode
    from winrt.windows.storage.streams import Buffer
    from winrt.windows.media.ocr import OcrEngine
    from winrt.windows.globalization import Language
    im=image.convert("RGBA");im.thumbnail((1000,600))
    if min(im.size)<12:return []
    async def run():
        raw=im.tobytes("raw","BGRA")
        b=Buffer(len(raw));b.length=len(raw);memoryview(b)[:]=raw
        bitmap=SoftwareBitmap(BitmapPixelFormat.BGRA8,im.width,im.height,BitmapAlphaMode.IGNORE)
        try:
            bitmap.copy_from_buffer(b);engine=OcrEngine.try_create_from_language(Language(lang))
            if not engine:return []
            r=await asyncio.wait_for(engine.recognize_async(bitmap),timeout=4)
            return [line.text for line in r.lines]
        finally:bitmap.close()
    return asyncio.run(run())
HUD_REGIONS=((0,0,.28,.16),(.68,0,1,.36))
def mask_hud(im):
    from PIL import ImageDraw
    small=im.copy();d=ImageDraw.Draw(small);w,h=small.size
    for x,y,X,Y in HUD_REGIONS:d.rectangle((int(x*w),int(y*h),int(X*w),int(Y*h)),fill=(24,24,24))
    return small
def hud_candidate(box):
    x,y,X,Y=box;area=(X-x)*(Y-y)
    for a,b,A,B in HUD_REGIONS:
        overlap=max(0,min(X,A)-max(x,a))*max(0,min(Y,B)-max(y,b))
        if overlap>area*.25 or a<=(x+X)/2<=A and b<=(y+Y)/2<=B:return True
    return False
def inspect(rgb,brain=None,ocr=native_ocr,language="ja",verified_sign=None,exclude_hud=False,include_masks=False):
    # The caller chooses the exact game window; no network beyond the existing loopback VLM.
    im=Image.fromarray(rgb).convert("RGB");im.thumbnail((640,480))
    small=mask_hud(im) if exclude_hud else im.copy();small.thumbnail((320,240));buf=io.BytesIO();small.save(buf,format="JPEG",quality=80)
    if brain is None:
        local_request(23866,"/health",timeout=.5,cap=4096)
        brain=Brain()
    prompt=("Locate only clear objects in the game image. Return MINIFIED JSON with five keys: "
       "avatar, obstacle, navigation_sign, vending_machine, advertisement. Each value is an integer bounding box "
       "[left,top,right,bottom] on the 0..1000 coordinate system, or [] if absent. "
       "Never identify a person or transcribe text. No prose, markdown or extra keys.")
    data="data:image/jpeg;base64,"+base64.b64encode(buf.getvalue()).decode("ascii")
    raw=brain._chat(23866,[{"role":"user","content":[{"type":"text","text":prompt},{"type":"image_url","image_url":{"url":data}}]}],max_tokens=160,timeout=40)
    det=boxes(json_obj(raw))
    if exclude_hud:det=[d for d in det if not hud_candidate(d["box"])]
    for d in ocr_regions(det,allow_vlm_candidates=verified_sign is not None):
        x,y,X,Y=d["box"];w,h=im.size
        crop=im.crop((int(x*w),int(y*h),int(X*w),int(Y*h)))
        if d.get("source")=="vlm_hint":
            if verified_sign is None or not verified_sign(crop):continue
        try:
            lines=ocr(crop,language);d["cues"]=cue(lines)
            label=navigation_label(lines)
            if label:d["ocr_label"]=label
        except Exception:d["cues"]=[]
    # Ads never leave the recognition worker; unknown detections stay visibly uncertain.
    return [d for d in det if d["kind"]!="advertisement"] if not include_masks else det
def track_boxes(ref,cur,detections):
    """Short-term 2D visual track; no identity, metric position or collision claim."""
    if ref.shape!=cur.shape or ref.ndim!=2:return []
    h,w=ref.shape;aa=np.clip(ref*255,0,255).astype(np.uint8);bb=np.clip(cur*255,0,255).astype(np.uint8);out=[]
    for d in detections[:8]:
        x,y,X,Y=d["box"];mask=np.zeros_like(aa);mask[int(y*h):int(Y*h),int(x*w):int(X*w)]=255
        p=cv2.goodFeaturesToTrack(aa,28,.02,4,mask=mask)
        if p is None or len(p)<8:continue
        q,st,_=cv2.calcOpticalFlowPyrLK(aa,bb,p,None,winSize=(15,15),maxLevel=2)
        if q is None:continue
        back,st2,_=cv2.calcOpticalFlowPyrLK(bb,aa,q,None,winSize=(15,15),maxLevel=2)
        if back is None:continue
        keep=(st.ravel()!=0)&(st2.ravel()!=0)&(np.linalg.norm(back[:,0]-p[:,0],axis=1)<1.2)
        if keep.sum()<8 or keep.mean()<.65:continue
        M,inliers=cv2.estimateAffinePartial2D(p[keep,0],q[keep,0],method=cv2.RANSAC,ransacReprojThreshold=1.8)
        if M is None or inliers is None or inliers.sum()<8 or inliers.mean()<.7:continue
        scale=float(np.linalg.norm(M[:,0]));angle=math.degrees(math.atan2(M[1,0],M[0,0]))
        if not .75<=scale<=1.25 or abs(angle)>16:continue
        corners=np.array([[x*w,y*h],[X*w,y*h],[x*w,Y*h],[X*w,Y*h]])
        t=corners@M[:,:2].T+M[:,2];lo=t.min(0)/[w,h];hi=t.max(0)/[w,h]
        if np.any(lo<0) or np.any(hi>1):continue
        obj=dict(d);obj["box"]=[float(lo[0]),float(lo[1]),float(hi[0]),float(hi[1])];obj["tracked"]=True;obj["cues"]=[] # OCR cue belongs to old view
        out.append(obj)
    return out
class SemanticWorker:
    """One opt-in inference at a time, no startup of other services, no game input."""
    def __init__(self,infer=inspect,interval=6):
        self.infer=infer;self.interval=interval;self.lock=threading.Lock();self.busy=False;self.last=-1e9;self.result=None;self.error=False
    def submit(self,rgb,mono,frame_id,revision,now=None):
        now=time.monotonic() if now is None else now
        with self.lock:
            if self.busy or now-self.last<self.interval:return False
            self.busy=True;self.last=now
        rgb=rgb.copy();mono=mono.copy()
        def run():
            try:
                det=self.infer(rgb)
                with self.lock:self.result=(time.monotonic(),mono,frame_id,revision,det);self.error=False
            except Exception:
                with self.lock:self.result=None;self.error=True
            finally:
                with self.lock:self.busy=False
        threading.Thread(target=run,daemon=True).start()
        return True
    def current(self,mono,revision,now=None):
        now=time.monotonic() if now is None else now
        with self.lock:r=self.result;busy=self.busy;err=self.error
        if r is None:return [],"thinking" if busy else "unavailable" if err else "waiting"
        stamp,ref,frame_id,rev,det=r
        age=now-stamp
        if rev!=revision or mono.shape!=ref.shape or not 0<=age<=10.:return [],"stale"
        delta=float(np.mean(np.abs(mono-ref)))
        if delta<=.025:
            h,w=mono.shape;valid=[]
            for item in det:
                x,y,X,Y=item["box"];x,y,X,Y=int(x*w),int(y*h),int(X*w),int(Y*h)
                if X<=x or Y<=y:continue
                if float(np.mean(np.abs(mono[y:Y,x:X]-ref[y:Y,x:X])))<=.045:valid.append(item)
            return valid,("visual_hint" if age<=2.5 else "cached_hint") if valid else "stale"
        # A moving view is only allowed a verified geometric track, never stale OCR.
        if delta<.16 and now-stamp<=1.0:
            tracked=track_boxes(ref,mono,det)
            if tracked:return tracked,"tracked_hint"
        return [],"stale"
def voice_intent(text):
    """Untrusted speech is an observation; it never authorizes motion."""
    t=unicodedata.normalize("NFKC",text).strip().lower().strip(" .!?\u3002\uFF01\uFF1F")
    words={"stop":{"stop","stop now","emergency stop","\u6b62\u307e\u3063\u3066","\u505c\u6b62"},"follow_request":{"follow me","\u3064\u3044\u3066\u304d\u3066"},"look_request":{"look around","\u5468\u308a\u3092\u898b\u3066"},"location_question":{"where are we","\u3053\u3053\u306f\u3069\u3053"}}
    k=next((k for k,v in words.items() if t in v),"conversation" if t else "silence")
    return {"intent":k,"motion_allowed":False,"requires_owner_verification":k not in ("silence","stop"),"transcript_saved":False}
def recognize_audio(wav,lang="auto",asr=None):
    from audio import ASR,decode_wav
    x,hz=decode_wav(wav);v=(asr or ASR()).transcribe(x,hz,lang)
    return voice_intent(v)
