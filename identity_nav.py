"""Persistent visual landmark IDs and bounded private-space autonomous exploration.
Relative view identity, not metric pose. Never translates on lost/ambiguous vision.
"""
from dataclasses import dataclass
import argparse,json,time,uuid,os
from pathlib import Path
import numpy as np
import cv2
from autonomous_controller import Live,Admission,Lease,RUNS,verified,publish_status
from capture_wgc import collect
cv2.setNumThreads(1)
MOVES=('right','left','forward','backward')
INVERSE={'right':'left','left':'right','forward':'backward','backward':'forward'}
MAX_PLACES=24
MAX_FEATURES=420
def features(img):
    h,w=img.shape
    mask=np.ones((h,w),np.uint8)*255
    mask[:int(.15*h)]=0;mask[int(.94*h):]=0;mask[:int(.36*h),int(.70*w):]=0
    orb=cv2.ORB_create(nfeatures=MAX_FEATURES,edgeThreshold=16,patchSize=31,fastThreshold=10)
    keys,desc=orb.detectAndCompute(np.clip(img*255,0,255).astype(np.uint8),mask)
    if desc is None or len(desc)<35:raise ValueError('insufficient features')
    return np.float32([(k.pt[0]/w,k.pt[1]/h) for k in keys]),desc

def correspondence(a,b):
    ap,ad=a;bp,bd=b
    if min(len(ad),len(bd))<16:return None
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    def mutual(d,e):
        return {x[0].queryIdx:x[0].trainIdx for x in bf.knnMatch(d,e,k=2) if len(x)==2 and x[0].distance<.78*x[1].distance and x[0].distance<62}
    f=mutual(ad,bd);r=mutual(bd,ad)
    pairs=np.asarray([(i,j) for i,j in f.items() if r.get(j)==i],dtype=np.int32)
    if len(pairs)<24:return None
    x=ap[pairs[:,0]];y=bp[pairs[:,1]]
    m,keep=cv2.findHomography(x,y,cv2.RANSAC,.009)
    if m is None or keep is None:return None
    yes=keep.ravel().astype(bool);pairs=pairs[yes];x=x[yes];y=y[yes]
    if len(x)<24 or yes.mean()<.70:return None
    cells=len(set((int(q[0]*5),int(q[1]*4)) for q in x))
    if cells<4:return None
    e=np.linalg.norm(cv2.perspectiveTransform(x[:,None,:],m)[:,0,:]-y,axis=1)
    if float(np.median(e))>.006:return None
    delta=float(np.median(np.linalg.norm(x-y,axis=1)))
    return {'pairs':pairs,'inliers':len(pairs),'cells':cells,'delta':delta,'ratio':float(yes.mean())}

@dataclass
class Template:
    p:np.ndarray
    d:np.ndarray
    ids:np.ndarray

class PatternMap:
    def __init__(self):
        self.places={};self.serial=0;self.edges=[]
    def add(self,frames,previous=None):
        if len(self.places)>=MAX_PLACES:raise ValueError('place limit')
        ident=uuid.uuid4().hex
        refs=list(self.places.get(previous,[]));templates=[]
        for p,d in frames:
            ids=np.full(len(d),-1,dtype=np.int64)
            for t in refs+templates:
                q=correspondence((p,d),(t.p,t.d))
                if q:
                    for j,k in q['pairs']:
                        if ids[j]<0 and t.ids[k] not in ids:ids[j]=t.ids[k]
            for j in np.flatnonzero(ids<0):
                self.serial+=1;ids[j]=self.serial
            templates.append(Template(p,d,ids))
        self.places[ident]=templates
        return ident
    def candidates(self,view,limit=.016):
        hits=[]
        for name,templates in self.places.items():
            best=None
            for t in templates:
                q=correspondence(view,(t.p,t.d))
                if not q:continue
                unique=len(set(t.ids[q['pairs'][:,1]].tolist()))
                # A nearby but different view is not the same place.
                if unique<45 or q['delta']>limit or q['ratio']<.78:continue
                score=unique/(1+85*q['delta'])
                h=(score,unique,q['delta'],name)
                if best is None or h[0]>best[0]:best=h
            if best:hits.append(best)
        hits.sort(reverse=True)
        return hits
    def recognize(self,view):
        hits=self.candidates(view)
        if not hits:return None
        if len(hits)>1 and hits[0][0]<1.30*hits[1][0]:return None
        return hits[0][3]
    def novel(self,views,previous):
        # Reject both ambiguity and disconnected/sudden scene changes.
        if not consistent(views) or any(self.candidates(v) for v in views):return False
        for v in views:
            if not any((q:=correspondence(v,(t.p,t.d))) and q['inliers']>=45 and .017<q['delta']<=.12 for t in self.places[previous]):return False
        return True
    def save(self,path,epoch):
        arrays={};meta={'epoch':epoch,'serial':self.serial,'places':[],'edges':self.edges}
        for i,(ident,templates) in enumerate(self.places.items()):
            meta['places'].append([ident,len(templates)])
            for j,t in enumerate(templates):
                key=f'{i}_{j}';arrays['p'+key]=t.p;arrays['d'+key]=t.d;arrays['i'+key]=t.ids
        arrays['meta']=np.array(json.dumps(meta))
        temp=path.with_name(path.stem+'.tmp.npz');np.savez_compressed(temp,**arrays);os.replace(temp,path)
    @classmethod
    def load(cls,path,epoch):
        obj=cls()
        with np.load(path,allow_pickle=False) as z:
            meta=json.loads(str(z['meta']))
            if meta['epoch']!=epoch or len(meta['places'])>MAX_PLACES:raise ValueError('different connection epoch')
            obj.serial=meta['serial'];obj.edges=meta['edges']
            for i,(ident,n) in enumerate(meta['places']):
                if not 1<=n<=6:raise ValueError('invalid template count')
                ts=[]
                for j in range(n):
                    k=f'{i}_{j}';p=z['p'+k];d=z['d'+k];ids=z['i'+k]
                    if len(p)>MAX_FEATURES or p.shape!=(len(d),2) or d.shape!=(len(p),32) or ids.shape!=(len(p),):raise ValueError('invalid template')
                    ts.append(Template(p,d,ids))
                obj.places[ident]=ts
        return obj

def vote(atlas,views):
    hits=[atlas.recognize(v) for v in views]
    valid=[v for v in hits if v]
    if len(valid)>=2 and len(set(valid))==1:return valid[0]
    return None

def region_vote(atlas,views):
    # A stable local region is useful even when two nearby exact viewpoints alias.
    # Never label the region as either individual place.
    sets=[]
    for v in views:
        h=atlas.candidates(v,limit=.045)
        if not h or h[0][1]<90:return None
        c={x[3] for x in h if x[0]>=h[0][0]/1.30 and x[1]>=90}
        if not 1<=len(c)<=3:return None
        sets.append(c)
    common=set.intersection(*sets);combined=set.union(*sets)
    if not common or len(combined)>3:return None
    connected={a:set() for a in atlas.places}
    for a,b,_ in atlas.edges:connected[a].add(b);connected[b].add(a)
    start=next(iter(common));near={start}|connected[start]
    near|=set().union(*(connected[a] for a in tuple(near)))
    if not combined<=near:return None
    return 'region:'+','.join(sorted(combined))

def member_ids(node):
    return node.removeprefix('region:').split(',') if node.startswith('region:') else [node]

def same_region(a,b):
    return bool(a and b and set(member_ids(a))&set(member_ids(b)))

def locate(atlas,views):
    return vote(atlas,views) or region_vote(atlas,views)

def consistent(views):
    base=views[0]
    return all((q:=correspondence(base,v)) is not None and q['inliers']>=45 and q['delta']<=.008 for v in views[1:])

def sample(live,n=3):
    # Grouped captures are cheaper than starting/stopping one recorder for each frame.
    from ui_role import current as hud_role
    if not live.admit() or hud_role(live.world)!='gameplay':raise RuntimeError('gameplay not verified')
    frames,_,_=collect(n,size=(640,480))
    return [features(g) for g in frames]

def reacquire(atlas,live,deadline,progress=lambda:None):
    # LOST is a recoverable state; no input while the image identity is uncertain.
    for _ in range(6):
        if not live.admit() or time.monotonic()>=deadline:return None
        progress()
        try:
            views=sample(live);hit=locate(atlas,views)
            if hit:return hit
        except (ValueError,RuntimeError):pass
    return None

def pick(atlas,node,offset,attempts,bounds=1):
    # Search a small teacher-cleared square; offsets are action counts, NEVER metres.
    delta={'right':(1,0),'left':(-1,0),'forward':(0,1),'backward':(0,-1)}
    options=[]
    for a,(dx,dy) in delta.items():
        nxt=(offset[0]+dx,offset[1]+dy)
        if max(map(abs,nxt))>bounds:continue
        options.append((attempts.get((node,a),0),sum(map(abs,nxt)),MOVES.index(a),a,nxt))
    return min(options,default=None)

def explore(live,seconds,steps,path,resume=False):
    # Explicitly teacher-cleared local square only. No public or unattended operation.
    deadline=time.monotonic()+seconds
    atlas=PatternMap.load(path,live.epoch) if resume else PatternMap()
    if not resume and path.exists():raise FileExistsError('preserve previous session map; use new session file')
    start_views=sample(live)
    if not consistent(start_views):return {'state':'REVIEW','reason':'initial pattern unstable','verified_steps':0}
    if resume:
        node=locate(atlas,start_views)
        if node is None:node=reacquire(atlas,live,deadline)
        if node is None:return {'state':'REVIEW','reason':'saved map could not be relocalized','verified_steps':0,'places':len(atlas.places)}
    else:node=atlas.add(start_views)
    origin=member_ids(node);offset=(0,0);attempts={};rows=[];recoveries=0;micro_steps=0;closures=0;started_in_region=node.startswith('region:')
    atlas.save(path,live.epoch)
    for _ in range(steps):
        if not live.admit():return {'state':'STOPPED','reason':'admission lost','verified_steps':len(rows),'places':len(atlas.places),'recovered':recoveries}
        if time.monotonic()>=deadline:break
        hit=locate(atlas,sample(live))
        if not same_region(hit,node):
            publish_status('RELOCALIZING',verified_steps=len(rows),places=len(atlas.places))
            hit=reacquire(atlas,live,deadline)
            if not same_region(hit,node):return {'state':'REVIEW','reason':'location not recovered; no blind input','verified_steps':len(rows),'places':len(atlas.places),'recovered':recoveries}
            recoveries+=1
        if hit is not None:node=hit
        choice=pick(atlas,node,offset,attempts)
        if choice is None:break
        _,_,_,a,nxt=choice;attempts[node,a]=attempts.get((node,a),0)+1
        if not live.admit():return {'state':'STOPPED','reason':'admission lost','verified_steps':len(rows),'places':len(atlas.places),'recovered':recoveries}
        if time.monotonic()>=deadline:break
        r,_=live.action(a,.2)
        if not verified(r,a):
            return {'state':'REVIEW','reason':'movement or neutral unverified','verified_steps':len(rows),'places':len(atlas.places),'recovered':recoveries}
        views=sample(live)
        if not all(any((q:=correspondence(v,(t.p,t.d))) and q['inliers']>=45 and q['delta']<=.12 for origin_id in origin for t in atlas.places[origin_id]) for v in views):return {'state':'REVIEW','reason':'outside confirmed visual envelope','verified_steps':len(rows),'places':len(atlas.places)}
        target=vote(atlas,views)
        was_known=target is not None
        if target is None:
            # Novel ID requires independent consistent evidence, no existing match in ANY view.
            if not node.startswith('region:') and atlas.novel(views,node) and len(atlas.places)<MAX_PLACES:
                target=atlas.add(views,node)
            else:
                target=region_vote(atlas,views)
            if target is None:
                publish_status('RELOCALIZING',verified_steps=len(rows),places=len(atlas.places));target=reacquire(atlas,live,deadline)
                if target is not None:recoveries+=1
        if target is None:
            return {'state':'REVIEW','reason':'endpoint ambiguous after recovery','verified_steps':len(rows),'places':len(atlas.places),'recovered':recoveries}
        if target==node or target.startswith('region:') or node.startswith('region:'):
            # Motion was independently verified, but still within the same visual region.
            # Maintain the bounded command offset, never invent an exact place or traversable edge.
            micro_steps+=1
        else:
            if was_known:closures+=1
            atlas.edges.append([node,target,a]);atlas.save(path,live.epoch)
        rows.append(a);node=target;offset=nxt
        publish_status('RUNNING',verified_steps=len(rows),last_action=a,places=len(atlas.places),recoveries=recoveries,location_mode='region' if node.startswith('region:') else 'place',feature_ids=atlas.serial)
    return {'state':'COMPLETE','verified_steps':len(rows),'places':len(atlas.places),'feature_ids':atlas.serial,'recovered':recoveries,'same_region_steps':micro_steps,'known_place_returns':closures,'started_in_region':started_in_region,'actions':rows,'metric':False}

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--world',required=True);p.add_argument('--seconds',type=int,default=100,choices=range(1,121));p.add_argument('--steps',type=int,default=12,choices=range(1,31));p.add_argument('--teacher-cleared-square',action='store_true');p.add_argument('--resume-latest',action='store_true')
    for k in ('muse-released','private-solo','owner-present','gameplay-visible','clear-floor','manual-stop-ready'):p.add_argument('--'+k,action='store_true')
    a=p.parse_args()
    if not a.teacher_cleared_square:p.error('fresh teacher-cleared square required')
    permit=Admission(a.muse_released,a.private_solo,a.owner_present,a.gameplay_visible,a.clear_floor,a.manual_stop_ready)
    with Lease():
        live=Live(a.world,permit);publish_status('RUNNING',verified_steps=0)
        try:
            path=max(RUNS.glob('identity-*.npz'),key=lambda x:x.stat().st_mtime) if a.resume_latest else RUNS/('identity-'+uuid.uuid4().hex+'.npz')
            out=explore(live,a.seconds,a.steps,path,a.resume_latest)
        except BaseException:publish_status('STOPPED',reason='exception or interruption');raise
        publish_status(out['state'],**{k:v for k,v in out.items() if k!='state' and k!='actions'})
    print(json.dumps(out,allow_nan=False))
