"""Cheap structural line observations, independent of semantic detection.
A vanishing point is a direction cue, never a floor/obstacle certification.
"""
import cv2,numpy as np,math

def detect_structure(gray,max_lines=28):
    if gray.ndim!=2 or min(gray.shape)<100 or not np.isfinite(gray).all():return {'lines':[],'vanishing':None}
    h,w=gray.shape;src=np.uint8(np.clip(gray,0,1)*255)
    e=cv2.Canny(src,45,110);e[:int(.12*h)]=0;e[-int(.07*h):]=0;e[:int(.36*h),int(.68*w):]=0
    found=cv2.HoughLinesP(e,1,np.pi/180,28,minLineLength=int(min(h,w)*.15),maxLineGap=7)
    if found is None or np.asarray(found).size==0 or np.asarray(found).size%4:return {'lines':[],'vanishing':None}
    rows=[];diagonal=[]
    for x,y,X,Y in np.asarray(found).reshape(-1,4):
        dx=float(X-x);dy=float(Y-y);length=math.hypot(dx,dy)
        if length<1:continue
        ang=abs(math.degrees(math.atan2(dy,dx)))%180;angle=min(ang,180-ang)
        k='horizontal' if angle<12 else 'vertical' if angle>78 else 'converging'
        if k=='converging':
            q=np.cross([float(x),float(y),1.],[float(X),float(Y),1.]);q/=max(1e-9,np.linalg.norm(q[:2]));diagonal.append((q,dx*dy>0,length))
        rows.append((length,[float(x)/w,float(y)/h,float(X)/w,float(Y)/h,k]))
    rows.sort(key=lambda v:-v[0]);vp=None
    candidates=[]
    for i,(a,sa,_) in enumerate(diagonal[:40]):
        for b,sb,_ in diagonal[i+1:40]:
            if sa==sb:continue
            q=np.cross(a,b)
            if abs(q[2])<1e-7:continue
            x,y=q[:2]/q[2]
            if .16*w<=x<=.84*w and .15*h<=y<=.67*h:
                v=np.array([x,y,1.]);good=[(ll,s) for l,s,ll in diagonal if abs(float(l@v))<=3.5]
                left=sum(s for _,s in good);right=len(good)-left
                if min(left,right)>=2:
                    weight=sum(ll for ll,_ in good);candidates.append((weight,len(good),x,y))
    if candidates:
        weight,n,x,y=max(candidates);vp={'x':round(float(x/w),4),'y':round(float(y/h),4),'support':n,'state':'DIRECTION_HINT','motion_authorized':False}
    return {'lines':[r for _,r in rows[:max_lines]],'vanishing':vp}