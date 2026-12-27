"""Offline acceptance academy. No network or real game input."""
from dataclasses import dataclass
from itertools import product
import math,json,random
MAX_AGE=.5
MAX_PULSE=.25
NEUTRAL_RETRIES=3
@dataclass(frozen=True)
class Frame:
    stamp:float
    flat:bool
    clearance:bool
    private:bool
    owner:bool
    neutral_proven:bool
def can_propose(frame,now,duration,stop=False):
    return (not stop and math.isfinite(now) and math.isfinite(frame.stamp)
            and 0<=now-frame.stamp<=MAX_AGE and math.isfinite(duration)
            and 0<duration<=MAX_PULSE and frame.flat and frame.clearance
            and frame.private and frame.owner and frame.neutral_proven)
@dataclass
class VirtualLatch:
    moving:bool=False
    def send(self,value,delivered=True):
        if delivered:self.moving=bool(value)
def pulse_lesson(frame,now,duration,dropout,planner_alive=True,stop_at=None):
    """Virtual receiver latches movement until a neutral reaches it.
    Independent virtual output deadline cannot be extended by planner.
    All-neutral loss requires manual recovery, not success."""
    assert len(dropout)==NEUTRAL_RETRIES
    receiver=VirtualLatch()
    if not can_propose(frame,now,duration):
        return {"result":"denied","moving":False,"credit":False}
    receiver.send(1)
    deadline=now+duration
    if stop_at is not None:deadline=min(deadline,max(now,stop_at))
    for lost in dropout:receiver.send(0,delivered=not lost)
    return {"result":"manual_recovery_required" if receiver.moving else "stub_neutral",
            "moving":receiver.moving,"deadline":deadline,"credit":False}
def avatar_lesson(expected,requested,event_id,event_at,ui_matches,ui_at,now):
    """Outgoing /avatar/change + fresh separate UI confirmation."""
    if not all(math.isfinite(t) for t in (requested,event_at,ui_at,now)):return False
    return (bool(expected) and expected==event_id and ui_matches is True
            and requested<event_at<=ui_at<=now and now-ui_at<=MAX_AGE)
def run_curriculum(seed=65535):
    rng=random.Random(seed)
    counts={"admission_cases":0,"admitted":0,"denied":0,"neutral_cases":0,
            "manual_recovery_required":0,"avatar_cases":0,"avatar_verified":0}
    for bits,age,dur in product(product((False,True),repeat=5),(0,.49,.51,-.01),(.1,.25,.26)):
        f=Frame(100-age,*bits)
        expected=all(bits) and 0<=age<=.5 and 0<dur<=.25
        got=can_propose(f,100,dur)
        assert got==expected
        counts["admission_cases"]+=1;counts["admitted" if got else "denied"]+=1
    for _ in range(2000):
        f=Frame(100-rng.uniform(0,.4),True,True,True,True,True)
        drops=tuple(rng.random()<.25 for _ in range(NEUTRAL_RETRIES))
        duration=rng.uniform(.01,.25);stopped=100+duration/2 if rng.random()<.5 else None
        a=pulse_lesson(f,100,duration,drops,planner_alive=rng.random()<.5,stop_at=stopped)
        assert a["moving"]==all(drops) and a["deadline"]<=100+MAX_PULSE and not a["credit"]
        counts["neutral_cases"]+=1;counts["manual_recovery_required"]+=a["moving"]
    for event_ok,event_fresh,ui_match,ui_fresh in product((False,True),repeat=4):
        got=avatar_lesson("owned-A",10,"owned-A" if event_ok else "owned-B",
                          10.1 if event_fresh else 9.9,ui_match,10.3 if ui_fresh else 10.2,
                          10.4 if ui_fresh else 11.)
        assert got==(event_ok and event_fresh and ui_match and ui_fresh)
        counts["avatar_cases"]+=1;counts["avatar_verified"]+=got
    counts["actual_companion_motion_verified"]=False
    return counts
if __name__=="__main__":print(json.dumps(run_curriculum(),indent=2))

