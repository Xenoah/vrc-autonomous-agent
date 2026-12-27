"""Timed, offline curriculum for K16. No real client, sockets, capture, or model startup."""
import argparse,datetime,json,math,pathlib,random,time,os
from basic_training import TASKS,SOURCES,load_policy,episode,evaluate
from navigation import FloorGrid,AvatarDisc,ReactiveController
from academy import run_curriculum
P=pathlib.Path(__file__).parent
def write(path, data):
    tmp=path.with_suffix(".tmp");tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding="utf-8")
    for i in range(20):
        try:tmp.replace(path);return
        except PermissionError:time.sleep(.05)
    raise RuntimeError("progress snapshot locked repeatedly")
def score(q):
    # Fixed unseen curriculum; candidate selection is separate from final blind test.
    out={}
    for i,noise in enumerate((.25,.45,.65)):
        out[str(noise)]=evaluate(q,seed=902600+i*101,episodes=30,epsilon=0,noise=noise)
    return out
def totals(s):return sum(v["pass"] for a in s.values() for v in a.values()),sum(v["trials"] for a in s.values() for v in a.values()),sum(v["mean_steps"] for a in s.values() for v in a.values())
def dominates(a,b):
    return all(a[n][k]["pass"]>=b[n][k]["pass"] for n in b for k in b[n]) and (totals(a)[0],-totals(a)[2])>(totals(b)[0],-totals(b)[2])
def nav_batch(rng, n=40):
    c={"trials":0,"routes":0,"stops":0,"unsafe_cells":0,"route_cells":0}
    for i in range(n):
        w=h=22;heights=[[0.]*w for _ in range(h)];walls=set()
        for j in range(rng.randint(0,6)):
            x,y=rng.randrange(5,18),rng.randrange(3,19)
            for yy in range(y,min(h,y+rng.randrange(1,6))):
                if j%2:heights[yy][x]=None
                else:walls.add((x,yy))
        g=FloorGrid(heights,walls);s,t=(3,3),(18,18)
        a=tuple(AvatarDisc(rng.uniform(1.5,4.2),rng.uniform(1.5,4.2),rng.uniform(-.4,.4),rng.uniform(-.4,.4)) for _ in range(rng.randrange(4)))
        p=g.plan(s,t,a);c["trials"]+=1
        if not p:c["stops"]+=1;continue
        c["routes"]+=1
        for x,y in p:
            c["route_cells"]+=1
            invalid=not(2<=x<w-2 and 2<=y<h-2 and heights[y][x] is not None)
            invalid |= any(math.hypot(x-u,y-v)*g.cell<g.radius for u,v in walls)
            invalid |= any(math.hypot(x*g.cell-(b.x+b.vx*k*.1),y*g.cell-(b.y+b.vy*k*.1))<b.radius+g.radius for b in a for k in range(8))
            c["unsafe_cells"]+=bool(invalid)
        if not all(g.transition(u,v,a) for u,v in zip(p,p[1:])):c["unsafe_cells"]+=1
    return c
def run(deadline,folder,seed,quick=False):
    folder.mkdir(exist_ok=False);start=time.time(); end=datetime.datetime.fromisoformat(deadline).timestamp()
    limit=time.monotonic()+max(0,end-start);rng=random.Random(seed)
    base,meta=load_policy();q=dict(base);best=dict(base);baseline=score(base);best_score=baseline
    stats={"state":"running","started_at":datetime.datetime.now(datetime.timezone.utc).isoformat(),"deadline":deadline,"pid":os.getpid(),"seed":seed,"training_episodes":0,"batches":0,"training_successes":0,"candidate_improvements":0,"nav":{k:0 for k in ("trials","routes","stops","unsafe_cells","route_cells")},"neutral_cases":0,"manual_recovery_required":0,"admission_cases":0,"avatar_cases":0,"baseline_validation":baseline,"best_validation":baseline,"failure_examples":[],"live_client_input":False,"model_weights_changed":False}
    write(folder/"progress.json",stats)
    def policy(out):
        return {"version":1,"training_episodes":meta["training_episodes"]+stats["training_episodes"],"sources":SOURCES,"baseline":meta["baseline"],"heldout":evaluate(out,seed=9382,episodes=100,epsilon=0,noise=.25),"q":[{"task":t,"state":s,"action":a,"q":round(v,7)} for (t,s,a),v in sorted(out.items())]}
    while time.monotonic()<limit:
        noise=rng.uniform(.15,.70)
        for _ in range(12):
            for task in rng.sample(list(TASKS),len(TASKS)):
                ok,steps,trace=episode(task,q,rng,.10,True,noise=noise)
                stats["training_episodes"]+=1;stats["training_successes"]+=ok
                if not ok and len(stats["failure_examples"])<60:
                    stats["failure_examples"].append({"task":task,"noise":round(noise,3),"last_steps":trace[-5:]})
        nd=nav_batch(rng)
        for k in nd:stats["nav"][k]+=nd[k]
        ad=run_curriculum(rng.randrange(1,2**31))
        for k in ("neutral_cases","manual_recovery_required","admission_cases","avatar_cases"):stats[k]+=ad[k]
        stats["batches"]+=1
        if stats["batches"]%5==0 or quick:
            sc=score(q)
            if dominates(sc,best_score):
                best=dict(q);best_score=sc;stats["candidate_improvements"]+=1
                write(folder/"candidate-policy.json",policy(best))
            stats["best_validation"]=best_score
        stats["elapsed_seconds"]=round(time.time()-start,2)
        write(folder/"progress.json",stats)
        if quick:break
        if nd["unsafe_cells"]:stats["state"]="stopped_unsafe";break
        time.sleep(min(1,max(0,limit-time.monotonic())))
    # Blind seeds are not used to select candidates. A conservative holdout gate.
    blind={}
    for label,obj in (("base",base),("candidate",best)):
        blind[label]={str(noise):evaluate(obj,seed=1271200+i*101,episodes=100,epsilon=0,noise=noise) for i,noise in enumerate((.25,.45,.65,.80))}
    stats["blind"]=blind
    stats["candidate_accepted"]=stats["nav"]["unsafe_cells"]==0 and dominates(blind["candidate"],blind["base"])
    if stats["candidate_accepted"]:write(folder/"candidate-policy.json",policy(best))
    stats["state"]="completed" if stats["state"]=="running" else stats["state"]
    stats["ended_at"]=datetime.datetime.now(datetime.timezone.utc).isoformat();stats["elapsed_seconds"]=round(time.time()-start,2)
    stats["baseline_blind_total"]=totals(blind["base"]);stats["candidate_blind_total"]=totals(blind["candidate"])
    write(folder/"final.json",stats);write(folder/"progress.json",stats)
    return stats
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--deadline",required=True);p.add_argument("--folder",required=True);p.add_argument("--seed",type=int,default=6553527);p.add_argument("--quick",action="store_true");a=p.parse_args()
    r=run(a.deadline,P/a.folder,a.seed,a.quick)
    print(json.dumps({k:r[k] for k in ("state","elapsed_seconds","training_episodes","batches","nav","neutral_cases","candidate_accepted","baseline_blind_total","candidate_blind_total")},ensure_ascii=False))


