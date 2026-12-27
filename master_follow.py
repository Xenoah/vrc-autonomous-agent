"""Metric master-follow proposal. Never issues game input."""
from dataclasses import dataclass
import math
@dataclass(frozen=True)
class FollowSample:
    age_s:float
    paired_owner:bool
    own_xyz:tuple|None
    target_xyz:tuple|None
    metric_verified:bool
    collision_clear:bool
    floor_clear:bool
    neutral_verified:bool
    same_instance:bool
def decide_follow(s:FollowSample,desired_m=1.8):
    if not 0<=s.age_s<=.5 or not s.paired_owner or not s.same_instance:
        return "STOP","owner lost or not paired"
    if not s.metric_verified or s.own_xyz is None or s.target_xyz is None:
        return "STOP","metric location unknown"
    if not s.neutral_verified or not s.floor_clear or not s.collision_clear:
        return "STOP","route or neutral unverified"
    if len(s.own_xyz)!=3 or len(s.target_xyz)!=3 or not all(math.isfinite(x) for x in (*s.own_xyz,*s.target_xyz)):
        return "STOP","bad telemetry"
    if abs(s.own_xyz[1]-s.target_xyz[1])>.5:return "STOP","vertical separation"
    d=math.hypot(s.target_xyz[0]-s.own_xyz[0],s.target_xyz[2]-s.own_xyz[2])
    if d<=desired_m+.2:return "HOLD","within following band"
    return "PLAN","path proposal only, verified clearance required for movement"
