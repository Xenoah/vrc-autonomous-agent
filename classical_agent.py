"""Deterministic, model-free decision proposal engine. No game input or capture."""
from dataclasses import dataclass,asdict
import math,random
from basic_training import TASKS,mask,load_policy,pick,episode
from navigation import FloorGrid,AvatarDisc,decide,example
@dataclass(frozen=True)
class Snapshot:
    age:float
    observed:bool
    private:bool
    player_count:int
    metric_geometry:bool
    neutral_confirmed:bool
    scene:str
    title_verified:bool=False
    instance_verified:bool=False
    owned_avatar:bool=False
    approved:bool=False
@dataclass(frozen=True)
class Decision:
    state:str
    action:str
    reason:str
    mode:str="proposal_only"
def gate(s:Snapshot,goal:str):
    if not math.isfinite(s.age) or not 0<=s.age<=.5 or not s.observed:
        return Decision("OBSERVE","STOP","fresh observation required")
    if s.scene in ("shop","purchase","unknown","modal"):
        return Decision("SAFE_STOP","STOP","unrecognized or purchase screen")
    if not s.private or s.player_count!=1:
        return Decision("SAFE_STOP","STOP","practice instance must be isolated")
    if goal=="travel":
        if not s.title_verified or not s.instance_verified:return Decision("MENU","VERIFY","match title, author and instance, not search rank")
        if not s.approved:return Decision("MENU","WAIT","owner-approved destination needed")
        return Decision("MENU","JOIN_PROPOSAL","verified isolated destination")
    if goal=="avatar":
        if not s.owned_avatar:return Decision("SAFE_STOP","STOP","no alternate owned avatar verified")
        if not s.approved:return Decision("MENU","WAIT","owner approval required")
        return Decision("MENU","CHANGE_PROPOSAL","verify fresh outgoing event and UI after change")
    if goal=="navigate":
        if s.scene!="floor":return Decision("SAFE_STOP","STOP","menu or unsafe scene")
        if not s.metric_geometry or not s.neutral_confirmed:return Decision("OBSERVE","STOP","metric support and neutral recovery unverified")
        return Decision("PLAN","PLAN","safe path check")
    return Decision("MENU","OBSERVE","observe before next input")
def skill_steps(name):
    if name not in TASKS:raise ValueError("unknown task")
    q,data=load_policy()
    ok,_,trace=episode(name,q,random.Random(2026),0,False,noise=0)
    return {"title":TASKS[name][1],"success":ok,"steps":[{"from":a,"action":b,"to":c,"q":q.get((name,a,b),0)} for a,b,c in trace],"heldout":data["heldout"][name],"simulation_only":True}
def scenario(kind):
    grid,start,goal,avatars=example()
    if kind=="cliff":grid.heights[12]=[None]*grid.w;grid=FloorGrid(grid.heights,grid.walls)
    if kind=="avatar":avatars=(AvatarDisc(goal[0]*grid.cell,goal[1]*grid.cell,0,0),)
    if kind not in ("clear","cliff","avatar","stale","unknown","shop","public"):raise ValueError("unknown scenario")
    snap=Snapshot(1.5 if kind=="stale" else .1,kind!="unknown",kind!="public",1,kind!="unknown",True,"shop" if kind=="shop" else "floor")
    d=gate(snap,"navigate")
    path=[]
    if d.action=="PLAN":
        n=decide(grid,start,goal,avatars,100,100.1,True,True)
        d=Decision("PLAN" if n.action=="STEP" else "SAFE_STOP",n.action,n.reason)
        if n.action=="STEP":path=grid.plan(start,goal,avatars)
    cells=[]
    ps=set(path)
    for y in range(grid.h):
        row=[]
        for x in range(grid.w):
            p=(x,y)
            row.append("start" if p==start else "goal" if p==goal else "cliff" if grid.z(p) is None else "wall" if p in grid.walls else "path" if p in ps else "avatar_buffer" if grid.safe(p,()) and not grid.safe(p,avatars) else "buffer" if not grid.safe(p,()) else "floor")
        cells.append(row)
    return {"scenario":kind,"decision":asdict(d),"cells":cells,"route_cells":len(path),"metres":round(max(0,len(path)-1)*grid.cell,2),"snapshot":asdict(snap),"live_motion":False}

