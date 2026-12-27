"""Rectified stereo depth for an opt-in, independently calibrated VR mirror.
No game-process access, injection, input, frame persistence or runtime launch.
"""
from dataclasses import dataclass
import numpy as np
import cv2

@dataclass(frozen=True)
class Calibration:
    fx: float
    fy: float
    cx: float
    cy: float
    baseline_m: float
    width: int
    height: int
    # Only calibrated rectified, synchronized, undistorted views are accepted.
    rectified: bool = False
    def valid(self):
        a=np.asarray([self.fx,self.fy,self.cx,self.cy,self.baseline_m],dtype=float)
        return bool(self.rectified and np.isfinite(a).all() and
            160<=self.width<=1280 and 96<=self.height<=720 and
            self.fx>0 and self.fy>0 and 0<=self.cx<self.width and
            0<=self.cy<self.height and .02<=self.baseline_m<=.15)

@dataclass
class DepthResult:
    state: str
    depth_m: np.ndarray
    disparity_px: np.ndarray
    valid_fraction: float
    reason: str = ''
    def summary(self):
        valid=np.isfinite(self.depth_m)
        return dict(state=self.state,reason=self.reason,valid_fraction=self.valid_fraction,
            median_m=float(np.median(self.depth_m[valid])) if valid.any() else None,
            metric=self.state=='VALID')

class StereoDepth:
    def __init__(self,calibration,num_disparities=64,block=5,max_skew_s=.010):
        if not calibration.valid():raise ValueError('calibrated rectified cameras required')
        if not 16<=num_disparities<calibration.width//2 or num_disparities%16:raise ValueError('invalid disparity range')
        if block not in (3,5,7,9) or not 0<max_skew_s<=.020:raise ValueError('invalid matching settings')
        self.c=calibration;self.n=num_disparities;self.block=block;self.skew=max_skew_s
        def matcher(lo):
            return cv2.StereoSGBM_create(minDisparity=lo,numDisparities=self.n,blockSize=block,
                P1=8*block*block,P2=32*block*block,disp12MaxDiff=1,uniquenessRatio=12,
                speckleWindowSize=40,speckleRange=2,preFilterCap=31,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.left=matcher(0);self.right=matcher(-self.n)
    def invalid(self,reason):
        shape=(self.c.height,self.c.width)
        return DepthResult('UNKNOWN',np.full(shape,np.nan,np.float32),np.full(shape,np.nan,np.float32),0.,reason)
    def compute(self,left,right,t_left,t_right):
        if not np.isfinite([t_left,t_right]).all() or abs(t_left-t_right)>self.skew:
            return self.invalid('unsynchronized pair')
        if left.shape!=right.shape or left.shape!=(self.c.height,self.c.width) or left.dtype!=np.uint8 or right.dtype!=np.uint8:
            return self.invalid('invalid grayscale pair')
        if left.std()<4 or right.std()<4 or np.array_equal(left,right):
            return self.invalid('blank or identical eye images')
        dl=self.left.compute(left,right).astype(np.float32)/16
        dr=self.right.compute(right,left).astype(np.float32)/16
        h,w=dl.shape
        yy,xx=np.indices(dl.shape)
        xr=np.rint(xx-dl).astype(np.int32)
        inside=(xr>=0)&(xr<w)
        xr=np.clip(xr,0,w-1)
        mirrored=dr[yy,xr]
        # Reject occlusions, zero/negative disparity, low texture and out-of-range depth.
        local_mean=cv2.boxFilter(left.astype(np.float32),-1,(9,9))
        local_sq=cv2.boxFilter(left.astype(np.float32)**2,-1,(9,9))
        textured=(local_sq-local_mean**2)>36
        valid=(dl>=.75)&(dl<self.n-1)&inside&textured&(mirrored<0)&(np.abs(dl+mirrored)<=1.)
        depth=np.full_like(dl,np.nan)
        depth[valid]=self.c.fx*self.c.baseline_m/dl[valid]
        valid &= (depth>=.15)&(depth<=20)
        depth[~valid]=np.nan;dl[~valid]=np.nan
        fraction=float(valid.mean())
        if fraction<.03:return self.invalid('insufficient consistent stereo support')
        return DepthResult('VALID',depth,dl,fraction)
    def point_cloud(self,result,stride=8,max_points=5000):
        if not 2<=stride<=64 or not 1<=max_points<=20000:raise ValueError('bounded point cloud required')
        if result.state!='VALID':return np.empty((0,3),np.float32)
        y,x=np.mgrid[0:self.c.height:stride,0:self.c.width:stride]
        z=result.depth_m[y,x];ok=np.isfinite(z)
        x=x[ok];y=y[ok];z=z[ok]
        points=np.column_stack(((x-self.c.cx)*z/self.c.fx,(y-self.c.cy)*z/self.c.fy,z))
        if len(points)>max_points:points=points[np.linspace(0,len(points)-1,max_points,dtype=int)]
        return points.astype(np.float32)
