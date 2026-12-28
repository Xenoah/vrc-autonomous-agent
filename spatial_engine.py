"""Small dependency-free (NumPy) geometry engine for verified depth meshes.
No hit is unknown, not permission to move. Not a physics authority for VRChat.
"""
import numpy as np
from dataclasses import dataclass
@dataclass
class Scene:
    vertices:np.ndarray
    faces:np.ndarray
    def __post_init__(self):
        self.vertices=np.asarray(self.vertices,dtype=float);self.faces=np.asarray(self.faces)
        if (self.vertices.ndim!=2 or self.vertices.shape[1]!=3 or not np.isfinite(self.vertices).all()
            or self.faces.ndim!=2 or self.faces.shape[1]!=3 or not np.issubdtype(self.faces.dtype,np.integer)
            or len(self.faces)>40000 or len(self.vertices)>20000 or (self.faces.size and
            (self.faces.min()<0 or self.faces.max()>=len(self.vertices)))):raise ValueError("invalid bounded mesh")
        tri=self.vertices[self.faces];self.a=tri[:,0];self.e1=tri[:,1]-self.a;self.e2=tri[:,2]-self.a
    def raycast(self,origin,direction,max_m=20.):
        o=np.asarray(origin,dtype=float);d=np.asarray(direction,dtype=float)
        if (o.shape!=(3,) or d.shape!=(3,) or not np.isfinite(o).all() or not np.isfinite(d).all()
            or not np.isfinite(max_m) or not 0<max_m<=20 or np.linalg.norm(d)<1e-9):raise ValueError("bad ray")
        d=d/np.linalg.norm(d)
        h=np.cross(d,self.e2);det=np.einsum("ij,ij->i",self.e1,h);valid=np.abs(det)>1e-8
        inv=np.divide(1.,det,out=np.zeros_like(det),where=valid);s=o-self.a
        u=inv*np.einsum("ij,ij->i",s,h);q=np.cross(s,self.e1)
        v=inv*(q@d);t=inv*np.einsum("ij,ij->i",self.e2,q)
        hits=valid&(u>=-1e-8)&(v>=-1e-8)&(u+v<=1+1e-8)&(t>1e-5)&(t<=max_m)
        if not hits.any():return {"state":"UNKNOWN","distance_m":None}
        k=int(np.argmin(np.where(hits,t,np.inf)))
        return {"state":"HIT","distance_m":float(t[k]),"point":(o+d*t[k]).tolist(),"face":k}

