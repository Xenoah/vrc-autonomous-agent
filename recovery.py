"""Observer recovery state machine with timeouts. No game input here."""
from dataclasses import dataclass
from enum import Enum
class Mode(str,Enum):
    TRACK="TRACK"
    RELOCALIZE="RELOCALIZE"
    TRANSITION="TRANSITION"
    FALL_RECOVERY="FALL_RECOVERY"
    ASK_GPT="ASK_GPT"
@dataclass
class Recovery:
    mode:Mode=Mode.TRACK
    since:float=0.
    last_good:float=0.
    def update(self,now,*,valid,world_loading=False,falling=False,telemetry_fresh=True):
        if world_loading:goal=Mode.TRANSITION
        elif falling:goal=Mode.FALL_RECOVERY
        elif not valid or not telemetry_fresh:goal=Mode.RELOCALIZE
        else:goal=Mode.TRACK
        if goal!=self.mode and self.mode!=Mode.ASK_GPT:self.mode=goal;self.since=now
        if valid and not world_loading and not falling and telemetry_fresh:
            self.mode=Mode.TRACK;self.last_good=now;self.since=now
        elif self.mode!=Mode.ASK_GPT and now-self.since>({Mode.TRANSITION:35.,Mode.FALL_RECOVERY:5.,Mode.RELOCALIZE:3.}.get(self.mode,3.)):
            self.mode=Mode.ASK_GPT;self.since=now
        fps=2 if self.mode==Mode.TRACK else 5 if self.mode in (Mode.RELOCALIZE,Mode.FALL_RECOVERY) else 1
        return {"state":self.mode.value,"input_allowed":self.mode==Mode.TRACK,"observe_fps":fps,"query_gpt":self.mode==Mode.ASK_GPT}
