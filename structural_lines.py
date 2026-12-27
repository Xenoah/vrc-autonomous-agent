"""Cheap structural line observations, independent of semantic detection.
A vanishing point is a direction cue, never a floor/obstacle certification.
"""
import cv2,numpy as np,math

def verify_line(edge,x,y,X,Y,gx=None,gy=None):
    """Sample the entire segment including its midpoint. Require continuous,
    orientation-consistent physical edge support rather than only two endpoints.
    Tolerance is in pixels of this analysis image, not world units.
    """
    dx=float(X-x);dy=float(Y-y);length=math.hypot(dx,dy)
    if length<8:return False
    n=max(17,min(160,int(length/2)+1));t=np.linspace(.03,.97,n)
    xx=x+dx*t;yy=y+dy*t;normal=np.array([-dy,dx])/length
    offsets=np.arange(-2,3);sx=np.rint(xx[:,None]+normal[0]*offsets).astype(int);sy=np.rint(yy[:,None]+normal[1]*offsets).astype(int)
    h,w=edge.shape;inside=(sx>=0)&(sx<w)&(sy>=0)&(sy<h);sx=np.clip(sx,0,w-1);sy=np.clip(sy,0,h-1)
    hits=inside&(edge[sy,sx]>0)
    if gx is not None and gy is not None:
        ax=gx[sy,sx];ay=gy[sy,sx];g=np.hypot(ax,ay);agreement=np.abs(ax*normal[0]+ay*normal[1])/np.maximum(g,1e-6)
        hits&=(g>12)&(agreement>=.82)
    supported=hits.any(axis=1)
    if supported.mean()<.88:return False
    # Each interval, especially the centre, has to be supported; isolated hits do not bridge a gap.
    bins=np.array_split(supported,5)
    if any(b.mean()<.75 for b in bins) or bins[2].mean()<.85:return False
    gaps=np.diff(np.r_[-1,np.flatnonzero(supported),n])-1
    if gaps.max(initial=0)>max(2,int(n*.07)):return False
    distance=np.where(hits,np.abs(offsets)[None,:],99).min(axis=1)[supported]
    return bool(len(distance) and np.quantile(distance,.9)<=2)

def detect_structure(gray,max_lines=28):
    if gray.ndim!=2 or min(gray.shape)<100 or not np.isfinite(gray).all():return {'lines':[],'vanishing':None}
    h,w=gray.shape;src=np.uint8(np.clip(gray,0,1)*255)
    e=cv2.Canny(src,45,110);e[:int(.12*h)]=0;e[-int(.07*h):]=0;e[:int(.36*h),int(.68*w):]=0
    found=cv2.HoughLinesP(e,1,np.pi/180,28,minLineLength=int(min(h,w)*.15),maxLineGap=7)
    if found is None or np.asarray(found).size==0 or np.asarray(found).size%4:return {'lines':[],'vanishing':None}
    gx=cv2.Sobel(src,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(src,cv2.CV_32F,0,1,ksize=3)
    rows=[];diagonal=[]
    for x,y,X,Y in np.asarray(found).reshape(-1,4):
        dx=float(X-x);dy=float(Y-y);length=math.hypot(dx,dy)
        if not verify_line(e,x,y,X,Y,gx,gy):continue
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