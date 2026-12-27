"""Four bounded, teacher-cleared movements acquire two relative baselines.
No raw frames leave memory; no use of metric pose or automatic navigation.
"""
import argparse,ctypes,json,time,uuid
from pathlib import Path
import numpy as np
from agent_supervisor import Admission,Lease,STOP,RUNS,game_status
from ui_role import current as role,ROLE
from connection_state import current as connection
from live_replay import window,append
from continuous_motion import pulse
from scan_3d import shot
from anchored_bundle import extract,baseline,merge_shared
from vision_motion import match_background

def closure(a,b):
    m=match_background(a,b,nfeatures=380)
    if m is None:return {'verified':False}
    x,y,ratio=m;err=float(np.median(np.linalg.norm(x-y,axis=1)))
    return {'verified':bool(len(x)>=40 and ratio>=.75 and err<=2.),'inliers':len(x),'median_px':round(err,3),'ratio':round(ratio,3)}

def survey(world,permit,pair="cross"):
    if pair not in ("cross","lateral"):raise ValueError("invalid baseline pair")
    if not permit.allowed() or STOP.exists():raise RuntimeError('fresh teacher handoff required')
    with Lease():
        h,pid=window();epoch=connection()['epoch'];d=json.loads(ROLE.read_text(encoding='utf-8'))
        def admit():
            link=connection()
            return bool(not STOP.exists() and link['state']=='IN_WORLD' and epoch and link['epoch']==epoch==d.get('epoch') and window()==(h,pid) and ctypes.windll.user32.GetForegroundWindow()==h and time.time()-d['updated']<=600)
        def move(direction):
            if not admit() or not all(game_status().values()) or role(world)!='gameplay':raise RuntimeError('fresh visual role lost')
            r,_,perf=pulse(direction,kind='move',duration=.15,admit=admit)
            ok=r.get('actual')=='move_'+direction+'_visual' and r.get('stop') and r.get('tracking_coverage',0)>=.85 and r.get('max_missing_pairs',99)<=3
            append({'source':'tool_live','observer':'shared_anchor_survey','id':uuid.uuid4().hex,'action':'osc_move_'+direction,'before':'gameplay','predicted':'move_'+direction+'_visual','actual':r.get('actual'),'grade':'matched' if ok else 'unverified','input_sent':True,'capture_before_after':True,'live_motion':True,'metric_position':False,'scores':r,'performance':perf,'record':'observer_verdict'})
            if not ok:raise RuntimeError('motion unverified; stop for teacher review')
            return shot()
        if not admit() or role(world)!='gameplay':raise RuntimeError('gameplay/connection not verified')
        a=shot();anchor=extract(a);h0,w0=a.shape;K=np.array([[w0/2,0,w0/2],[0,w0/2,h0/2],[0,0,1.]])
        views=[];closures=[]
        for outward,returning in ([('right','left'),('forward','backward')] if pair=='cross' else [('right','left'),('left','right')]):
            b=move(outward);a2=move(returning);c=closure(a,a2);closures.append(c)
            if not c['verified']:return {'state':'REVIEW','closures':closures,'merged':False,'reason':'anchor return unverified'}
            views.append(b)
        out=[];errors=[]
        for v in views:
            try:
                r=baseline(anchor,v,K);r.update({'world_key':world,'scan_id':uuid.uuid4().hex,'source':'actual_vrchat_wgc','intrinsics_assumed_hfov_deg':90,'metric':False,'raw_images_saved':False}); stem=RUNS/('relative-cloud-'+uuid.uuid4().hex[:8]+'.json');stem.write_text(json.dumps(r),encoding='utf-8');out.append(r)
            except ValueError as e:errors.append(str(e))
        result={'state':'COMPLETE','closures':closures,'scans':[{'points':r['point_count'],'parallax_deg':r['median_parallax_deg'],'reprojection_px':r['median_reprojection_px']} for r in out],'merged':False,'errors':errors,'metric':False}
        if len(out)==2:
            try:
                m=merge_shared(out[0],out[1],K);(RUNS/('merged-cloud-'+uuid.uuid4().hex[:8]+'.json')).write_text(json.dumps(m),encoding='utf-8');result['merged']=True;result['atlas']={k:v for k,v in m.items() if k!='points'}
            except ValueError as e:result['errors'].append(str(e))
        return result
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--world',required=True);p.add_argument('--pair',choices=('cross','lateral'),default='cross')
    for k in ('muse-released','private-solo','owner-present','gameplay-visible','clear-floor','manual-stop-ready'):p.add_argument('--'+k,action='store_true')
    a=p.parse_args();permit=Admission(a.muse_released,a.private_solo,a.owner_present,a.gameplay_visible,a.clear_floor,a.manual_stop_ready)
    print(json.dumps(survey(a.world,permit,a.pair)))