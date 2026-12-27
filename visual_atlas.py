"""Bounded, world-scoped visual atlas. Geometry is relative, never a movement grant."""
from dataclasses import dataclass
from collections import defaultdict,deque
import numpy as np,cv2,json,time
from sparse_world_map import SparseMap
from map_preview import map_paths
cv2.setNumThreads(1)
@dataclass(frozen=True)
class Landmark:
    key:str
    p:np.ndarray
    d:np.ndarray
def quality(a,b):
    """Bidirectional uniqueness + homography + distributed support."""
    if a.d.dtype!=np.uint8 or b.d.dtype!=np.uint8 or len(a.d)<16 or len(b.d)<16:return None
    bf=cv2.BFMatcher(cv2.NORM_HAMMING)
    def good(x,y):
        return {m[0].queryIdx:m[0].trainIdx for m in bf.knnMatch(x,y,k=2) if len(m)==2 and m[0].distance<.75*m[1].distance}
    f=good(a.d,b.d);r=good(b.d,a.d);pairs=[(i,j) for i,j in f.items() if r.get(j)==i]
    if len(pairs)<16:return None
    x=np.float32([a.p[i] for i,j in pairs]);y=np.float32([b.p[j] for i,j in pairs])
    M,inl=cv2.findHomography(x,y,cv2.RANSAC,.018)
    if M is None or inl is None:return None
    keep=inl.ravel()!=0;x=x[keep];y=y[keep]
    if len(x)<16 or len(x)/len(pairs)<.65:return None
    def cells(p):return len({(min(3,int(a*4)),min(2,int(b*3))) for a,b in p})
    coverage=min(cells(x),cells(y))
    if coverage<4:return None
    proj=cv2.perspectiveTransform(x[:,None,:],M)[:,0,:]
    err=float(np.median(np.linalg.norm(proj-y,axis=1)))
    if not np.isfinite(err) or err>.012:return None
    displacement=float(np.median(np.linalg.norm(x-y,axis=1)))
    return {"inliers":len(x),"ratio":round(len(x)/len(pairs),3),"coverage":coverage,"error_norm":round(err,5),"view_displacement":round(displacement,5),"delta_norm_x":round(float(np.median(y[:,0]-x[:,0])),5),"delta_norm_y":round(float(np.median(y[:,1]-x[:,1])),5)}
class WorldAtlas:
    def __init__(self,world,max_frames=128):
        if not world or not 2<=max_frames<=256:raise ValueError("world and bounded size required")
        self.world=world;self.max_frames=max_frames;self.nodes={};self.edges=set();self.alias={};self.components={};self.temporal=deque(maxlen=3)
    def add_map(self,survey,map_):
        if map_.world_key!=self.world:raise ValueError("world mismatch")
        if len(self.nodes)+len(map_.frames)>self.max_frames:raise ValueError("frame limit")
        new={}
        for k in map_.frames:
            key=f"{survey}:{k.name}"
            if key in self.nodes or key in new:raise ValueError("duplicate landmark")
            p=np.asarray(k.points,dtype=np.float32);d=k.descriptors
            if p.ndim!=2 or p.shape[1]!=2 or not np.isfinite(p).all() or np.any(p<0) or np.any(p>1) or d.dtype!=np.uint8 or d.shape!=(len(p),32) or not 16<=len(p)<=160:raise ValueError("invalid features")
            new[key]=Landmark(key,p.copy(),d.copy())
        self.nodes.update(new)
        for e in map_.edges:
            if len(e)==3:
                u,v=f"{survey}:{e[0]}",f"{survey}:{e[1]}"
                if u in new and v in new and u!=v:self.edges.add((u,v))
    def build_aliases(self):
        # Strong near-view equivalence only. No transitive chain merging: match each group representative.
        self.alias={}
        for k,n in self.nodes.items():
            representatives=[v for v in self.alias if self.alias[v]==v]
            found=[]
            for j in representatives:
                q=quality(n,self.nodes[j])
                if q and q["inliers"]>=45 and q["ratio"]>=.8 and q["coverage"]>=5 and q["view_displacement"]<=.035:found.append(j)
            self.alias[k]=found[0] if len(found)==1 else k
        # Observed adjacency plus near-view links form topological regions only,
        # not traversable or metric routes. Duplicate-view ambiguity is retained.
        graph=defaultdict(set)
        for u,v in list(self.edges)+list(self.alias.items()):
            graph[u].add(v);graph[v].add(u)
        self.components={};seen=set()
        for k in sorted(self.nodes):
            if k in seen:continue
            stack=[k];seen.add(k);members=[]
            while stack:
                u=stack.pop();members.append(u)
                for v in graph[u]:
                    if v not in seen:seen.add(v);stack.append(v)
            rep=min(members)
            for v in members:self.components[v]=rep
        return len(set(self.alias.values()))
    def locate(self,p,d,excluded=()):
        a=Landmark("query",p,d);hits=[];excluded=set(excluded)
        for key,b in self.nodes.items():
            if key in excluded:continue
            q=quality(a,b)
            if q:hits.append((q["inliers"],key,q))
        hits.sort(reverse=True,key=lambda x:x[0])
        if not hits:return {"state":"unknown","motion_allowed":False,"metric":False}
        n,k,q=hits[0];group=self.alias.get(k,k)
        ties=[(other,j,qq) for other,j,qq in hits if other>=n*.83]
        if any(self.alias.get(j,j)!=group for _,j,_ in ties):
            # Same connected local area or nearly identical image views remain
            # explicitly ambiguous in exact position, but perception need not freeze.
            regions={self.components.get(j) for _,j,_ in ties}
            if self.components and None not in regions and len(regions)==1:
                return {"state":"region_candidate","region":next(iter(regions)),"candidate_count":len(ties),"metric":False,"motion_allowed":False}
            if self.components and all(other>=80 and qq["view_displacement"]<=.011 and qq["coverage"]>=5 for other,j,qq in ties):
                return {"state":"view_equivalent_candidate","region":min(self.alias.get(j,j) for _,j,_ in ties),"candidate_count":len(ties),"metric":False,"motion_allowed":False}
            return {"state":"ambiguous","motion_allowed":False,"metric":False}
        return {"state":"candidate","landmark":k,"group":group,"quality":q,"metric":False,"motion_allowed":False}
    def confirm(self,observation,stamp,revision):
        if observation.get("state") not in ("candidate","region_candidate","view_equivalent_candidate") or not np.isfinite(stamp):
            self.temporal.clear();return "LOST"
        kind=observation["state"];k=(kind,observation.get("group",observation.get("region")))
        if self.temporal and (revision!=self.temporal[-1][2] or k!=self.temporal[-1][0] or not 0<stamp-self.temporal[-1][1]<=1.5):self.temporal.clear()
        self.temporal.append((k,stamp,revision))
        return ({"candidate":"RELOCALIZED_HINT","region_candidate":"REGION_HINT","view_equivalent_candidate":"VIEW_EQUIVALENT_HINT"}[kind]) if len(self.temporal)==3 else "VERIFYING"
    def route(self,start,goal):
        # Directed, observed transitions only. No inferred traversability or reversing.
        if start not in self.nodes or goal not in self.nodes:return []
        q=deque([[start]]);seen={start};adj=defaultdict(list)
        for a,b in sorted(self.edges):adj[a].append(b)
        while q:
            path=q.popleft();u=path[-1]
            if u==goal:return path
            for v in adj[u]:
                if v not in seen:seen.add(v);q.append(path+[v])
        return []
    def summary(self):
        return {"frames":len(self.nodes),"near_view_groups":len(set(self.alias.values())) if self.alias else len(self.nodes),"observed_directed_edges":len(self.edges),"topological_regions":len(set(self.components.values())),"feature_bytes":sum(n.p.nbytes+n.d.nbytes for n in self.nodes.values()),"metric":False,"motion_allowed":False}
def load_atlases(root=None):
    groups={}
    for i,path in enumerate(map_paths() if root is None else map_paths(root)):
        try:
            with np.load(path,allow_pickle=False) as z:world=json.loads(str(z["meta"]))["world"]
            a=groups.setdefault(world,WorldAtlas(world));a.add_map(str(i),SparseMap.load(path,world))
        except (OSError,ValueError,KeyError,IndexError,TypeError):continue
    for a in groups.values():a.build_aliases()
    return groups
def benchmark():
    # Stored user-approved private descriptors only; no raw frames/input and no private names in output.
    groups=load_atlases();rows=[];ms=[];total=0;unique=0;ambiguous=0;unknown=0;region=0
    for a in groups.values():
        for k,n in a.nodes.items():
            t=time.perf_counter();x=a.locate(n.p,n.d);ms.append((time.perf_counter()-t)*1000);total+=1
            if x["state"]=="candidate" and x["group"]==a.alias.get(k,k):unique+=1
            elif x["state"]=="ambiguous":ambiguous+=1
            elif x["state"] in ("region_candidate","view_equivalent_candidate"):region+=1
            else:unknown+=1
        rows.append(a.summary())
    return {"scope":"same-frame replay of stored feature arrays, no pose ground truth","world_groups":len(groups),"frames":total,"self_retrieval":unique,"ambiguous":ambiguous,"region_or_equivalent":region,"unknown":unknown,"median_ms":round(float(np.median(ms)),3) if ms else None,"p95_ms":round(float(np.percentile(ms,95)),3) if ms else None,"groups":rows}
if __name__=="__main__":print(json.dumps(benchmark()))
