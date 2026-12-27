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
DELTAS={'right':(1,0),'left':(-1,0),'forward':(0,1),'backward':(0,-1)}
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
        self.places={};self.serial=0;self.edges=[];self.checkpoint=None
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
    def candidates(self,view,limit=.016,preferred=()):
        hits=[]
        for name in sorted(self.places,key=lambda n:n not in preferred):
            templates=self.places[name]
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
    def recognize(self,view,preferred=()):
        hits=self.candidates(view,preferred=preferred)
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
        arrays={};meta={'epoch':epoch,'serial':self.serial,'places':[],'edges':self.edges,'checkpoint':self.checkpoint}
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
            obj.serial=meta['serial'];obj.edges=meta['edges'];obj.checkpoint=meta.get('checkpoint')
            for i,(ident,n) in enumerate(meta['places']):
                if not 1<=n<=6:raise ValueError('invalid template count')
                ts=[]
                for j in range(n):
                    k=f'{i}_{j}';p=z['p'+k];d=z['d'+k];ids=z['i'+k]
                    if len(p)>MAX_FEATURES or p.shape!=(len(d),2) or d.shape!=(len(p),32) or ids.shape!=(len(p),):raise ValueError('invalid template')
                    ts.append(Template(p,d,ids))
                obj.places[ident]=ts
        return obj

def vote(atlas,views,preferred=()):
    hits=[atlas.recognize(v,preferred) for v in views]
    valid=[v for v in hits if v]
    if len(valid)>=2 and len(set(valid))==1:return valid[0]
    return None

def region_vote(atlas,views,preferred=()):
    # A stable local region is useful even when two nearby exact viewpoints alias.
    # Never label the region as either individual place.
    sets=[]
    for v in views:
        h=atlas.candidates(v,limit=.045,preferred=preferred)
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

def locate(atlas,views,preferred=()):
    return vote(atlas,views,preferred) or region_vote(atlas,views,preferred)

def consistent(views):
    base=views[0]
    return all((q:=correspondence(base,v)) is not None and q['inliers']>=45 and q['delta']<=.008 for v in views[1:])

def sample(live,n=3):
    # Grouped captures are cheaper than starting/stopping one recorder for each frame.
    from ui_role import current as hud_role
    if not live.admit() or hud_role(live.world)!='gameplay':raise RuntimeError('gameplay not verified')
    frames,_,_=collect(n,size=(640,480))
    return [features(g) for g in frames]


def safe_sample(live):
    try:return sample(live)
    except (ValueError,RuntimeError):return None

def expected_places(atlas,node,action=None):
    # Dead reckoning is an ordering hint, not evidence of position.
    here=set(member_ids(node))
    next_ids={b for a,b,m in atlas.edges if a in here and m==action}
    return next_ids|here

def in_envelope(atlas,views,origin):
    return bool(views and all(any((q:=correspondence(v,(t.p,t.d))) and
        q['inliers']>=45 and q['delta']<=.12 for n in origin for t in atlas.places[n]) for v in views))

def reacquire(atlas,live,deadline,progress=lambda:None,*,preferred=(),accept=lambda v,h:True,return_views=False):
    # During LOST send no translation or rotation. Recheck live identity, admission
    # and all candidates, not just the dead-reckoning prediction.
    for _ in range(12):
        if not live.admit() or time.monotonic()>=deadline:return None
        progress()
        views=safe_sample(live)
        if not views or not consistent(views):continue
        hit=locate(atlas,views,preferred)
        if hit and accept(views,hit):return (hit,views) if return_views else hit
    return None

def blocked_feedback(before,after,result):
    # A mismatch alone is NOT a wall. Require reliable stationary output after
    # a command, strong matched features, and stopped motion. A wall is only a
    # hypothesis (could be menu/disabled movement etc.).
    if not before or not after or result.get('stop') is not True:return False
    if result.get('tracking_coverage',0)<.85 or result.get('max_missing_pairs',999)>3:return False
    if not consistent(after):return False
    return all((q:=correspondence(before[0],v)) and q['inliers']>=90 and q['delta']<=.003 for v in after)

def pick(atlas,node,offset,attempts,bounds=1,blocked=()):
    options=[]
    for a,(dx,dy) in DELTAS.items():
        if any(action==a and same_region(n,node) for n,action in blocked):continue
        nxt=(offset[0]+dx,offset[1]+dy)
        if max(map(abs,nxt))>bounds:continue
        options.append((attempts.get((node,a),0),sum(map(abs,nxt)),MOVES.index(a),a,nxt))
    return min(options,default=None)

def explore(live,seconds,steps,path,resume=False):
    deadline=time.monotonic()+seconds
    atlas=PatternMap.load(path,live.epoch) if resume else PatternMap()
    if not resume and path.exists():raise FileExistsError('preserve previous session map; use new session file')
    rows=[];recoveries=0;micro_steps=0;closures=0;collisions=0;attempts={};blocked=set()
    origin=[];offset=(0,0);node=None;started_in_region=False;predicted=None;unverified_relocalization=False
    def outcome(state,reason):
        return {'state':state,'reason':reason,'requested_steps':steps,'verified_steps':len(rows),
                'places':len(atlas.places),'feature_ids':atlas.serial,'recovered':recoveries,
                'same_region_steps':micro_steps,'known_place_returns':closures,'blocked_candidates':collisions,
                'started_in_region':started_in_region,'actions':rows,'command_offset':list(offset),
                'predicted_offset':list(predicted) if predicted is not None else None,
                'unverified_relocalization':unverified_relocalization,'metric':False}
    def checkpoint(pending=None):
        atlas.checkpoint={'origin':origin,'node':node,'offset':list(offset),'pending':list(pending) if pending is not None else None,
                          'attempts':[[n,a,c] for (n,a),c in attempts.items()],
                          'blocked':[[n,a] for n,a in sorted(blocked)]}
        atlas.save(path,live.epoch)
    def recover(preferred,accept):
        nonlocal recoveries
        def progress():
            publish_status('RELOCALIZING',verified_steps=len(rows),places=len(atlas.places),
                           command_offset=list(offset),predicted_offset=list(predicted) if predicted is not None else None,
                           blocked_candidates=collisions,recoveries=recoveries)
        hit=reacquire(atlas,live,deadline,progress,preferred=preferred,accept=accept,return_views=True)
        if hit:recoveries+=1
        return hit
    start_views=safe_sample(live)
    if resume:
        saved=atlas.checkpoint
        # An interrupted pulse cannot be assumed to have completed.
        if saved and saved.get('pending') is not None:return outcome('REVIEW','pending command requires teacher re-anchor')
        if saved:
            origin=saved['origin'];offset=tuple(saved['offset']);node=saved['node']
            if not origin or any(n not in atlas.places for n in origin) or any(n not in atlas.places for n in member_ids(node)) or len(offset)!=2 or max(map(abs,offset))>1:
                return outcome('REVIEW','invalid saved scope')
            attempts={(n,a):c for n,a,c in saved.get('attempts',[])}
            blocked={tuple(x) for x in saved.get('blocked',[])}
        else:
            # Legacy atlas resume only after the explicitly fresh teacher-cleared square.
            origin=[];node=None
        accept=lambda v,h: (node is None or same_region(node,h)) and (not origin or in_envelope(atlas,v,origin))
        h=locate(atlas,start_views,expected_places(atlas,node) if node else ()) if start_views and consistent(start_views) else None
        if not h or not accept(start_views,h):
            found=recover(expected_places(atlas,node) if node else (),accept)
            if not found:return outcome('REVIEW','saved map could not be relocalized')
            h,start_views=found
        node=h
        if not origin:origin=member_ids(node)
    else:
        if not start_views or not consistent(start_views):return outcome('REVIEW','initial pattern unstable')
        node=atlas.add(start_views);origin=member_ids(node)
    started_in_region=node.startswith('region:')
    checkpoint()
    while len(rows)<steps:
        if not live.admit():return outcome('STOPPED','admission lost')
        if time.monotonic()>=deadline:return outcome('PARTIAL','TIME_LIMIT')
        before=safe_sample(live)
        hit=locate(atlas,before,expected_places(atlas,node)) if before and consistent(before) else None
        if not same_region(hit,node) or not in_envelope(atlas,before,origin):
            found=recover(expected_places(atlas,node),lambda v,h:same_region(h,node) and in_envelope(atlas,v,origin))
            if not found:return outcome('REVIEW','location not recovered; no blind input')
            hit,before=found
        node=hit
        choice=pick(atlas,node,offset,attempts,blocked=blocked)
        if choice is None:return outcome('PARTIAL','no verified unblocked direction')
        _,_,_,a,nxt=choice;attempts[node,a]=attempts.get((node,a),0)+1
        if not live.admit():return outcome('STOPPED','admission lost')
        if time.monotonic()>=deadline:return outcome('PARTIAL','TIME_LIMIT')
        predicted=nxt
        preferred=expected_places(atlas,node,a)
        checkpoint(nxt)
        r,_=live.action(a,.2)
        motion_ok=verified(r,a)
        after=safe_sample(live)
        endpoint_recovered=False
        # If immediate capture lost, recover the visual feedback without issuing new movement.
        if not after or not consistent(after) or not in_envelope(atlas,after,origin):
            found=recover(preferred,lambda v,h:in_envelope(atlas,v,origin))
            if not found:return outcome('REVIEW','endpoint lost; pending command retained')
            recovered_node,after=found;endpoint_recovered=True
            if not set(member_ids(recovered_node))<=preferred:
                unverified_relocalization=True
                return outcome('REVIEW','relocalized at unexpected place; transition unknown, pending command retained')
        if not motion_ok:
            if blocked_feedback(before,after,r):
                collisions+=1;blocked.add((node,a));predicted=None;checkpoint()
                publish_status('OBSTACLE_CANDIDATE',verified_steps=len(rows),last_action=a,
                               command_offset=list(offset),blocked_candidates=collisions,places=len(atlas.places))
                continue
            return outcome('REVIEW','movement or neutral unverified; predicted offset not committed')
        target=vote(atlas,after,preferred)
        was_known=target is not None
        if target is None:
            if not node.startswith('region:') and atlas.novel(after,node) and len(atlas.places)<MAX_PLACES:
                target=atlas.add(after,node)
            else:target=region_vote(atlas,after,preferred)
            if target is None:
                found=recover(preferred,lambda v,h:in_envelope(atlas,v,origin))
                if found:
                    target,after=found;endpoint_recovered=True;was_known=not target.startswith('region:')
        if target is None:return outcome('REVIEW','endpoint ambiguous after recovery')
        if endpoint_recovered and not set(member_ids(target))<=preferred:
            unverified_relocalization=True
            return outcome('REVIEW','relocalized at unexpected place; transition unknown, pending command retained')
        if target==node or target.startswith('region:') or node.startswith('region:'):micro_steps+=1
        else:
            if was_known:closures+=1
            atlas.edges.append([node,target,a])
        rows.append(a);node=target;offset=nxt;predicted=None
        checkpoint()
        publish_status('RUNNING',verified_steps=len(rows),last_action=a,places=len(atlas.places),
                       recoveries=recoveries,location_mode='region' if node.startswith('region:') else 'place',
                       feature_ids=atlas.serial,command_offset=list(offset),blocked_candidates=collisions,metric=False)
    return outcome('COMPLETE','step budget')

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
