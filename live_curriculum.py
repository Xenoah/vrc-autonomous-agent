"""Bounded official-manual menu curriculum, automatic WGC visual grading.
Only menu toggle is permitted in autonomous drill; no translation, voice or external UI.
Calibration must be observed by a teacher and repeated after layout/scene drift.
"""
import argparse,json,time,socket,uuid,numpy as np
from pathlib import Path
from capture_wgc import collect
from live_replay import window,listener_matches,menu_once,append
BASE=Path(__file__).parent/"training-runs"
TEMPLATE=BASE/"curriculum-menu-calibration.npz"
QUEUE=BASE/"gpt-review-queue.jsonl"
LESSONS=[
 {"id":"menu_toggle","goal":"Open / close Quick Menu","reference":"https://docs.vrchat.com/docs/keyboard-and-mouse","backend":"OSC QuickMenuToggleRight","status":"visual_calibration"},
 {"id":"look","goal":"Left / right / stop","reference":"https://docs.vrchat.com/docs/osc-as-input-controller","backend":"OSC LookLeft/LookRight","status":"supervised_confirmed"},
 {"id":"walk","goal":"Forward, backward, strafe, stop","reference":"https://docs.vrchat.com/docs/keyboard-and-mouse","backend":"OSC MoveForward/Backward/Left/Right","status":"needs_metric_and_neutral"},
 {"id":"jump","goal":"Jump and land","reference":"https://docs.vrchat.com/docs/keyboard-and-mouse","backend":"OSC Jump","status":"needs_ground_and_metric"},
 {"id":"action_menu","goal":"Open action menu and inspect","reference":"https://docs.vrchat.com/docs/action-menu","backend":"teacher GUI","status":"needs_tool_input"},
 {"id":"world_travel","goal":"Identify world/creator, join own invite instance","reference":"https://docs.vrchat.com/docs/controls","backend":"teacher GUI","status":"needs_tool_input"},
 {"id":"avatar","goal":"Identify and select authorized avatar","reference":"https://docs.vrchat.com/docs/keyboard-and-mouse","backend":"teacher GUI","status":"needs_tool_input"}]
def image():
    frames,_,_=collect(4)
    return np.median(np.stack(frames),axis=0).astype(np.float32)
def roi(frame):
    if frame.shape!=(120,160):raise ValueError("unexpected frame shape")
    # Center overlay, normalized by window size. Banner or avatar RGB animation
    # is not a semantic control label; teacher must verify each new layout.
    return frame[30:100,45:115]
def distance(a,b):
    d=np.abs(roi(a)-roi(b))
    blocks=d.reshape(7,10,7,10).mean((1,3))
    return float(np.median(blocks))
def classify(frame,game,menu):
    separation=distance(game,menu)
    if separation<.045:return "unknown",{"separation":separation}
    dg,dm=distance(frame,game),distance(frame,menu)
    near=min(dg,dm);margin=abs(dg-dm)
    score={"game_distance":round(dg,5),"menu_distance":round(dm,5),"separation":round(separation,5),"margin":round(margin,5)}
    if near>max(.045,separation*.55) or margin<max(.022,separation*.28):
        return "unknown",score
    return ("gameplay" if dg<dm else "quick_menu"),score
def ask_gpt(reason,context):
    # Queue text only, no screenshot, identity, world URL, or microphone.
    BASE.mkdir(exist_ok=True)
    lesson="world_survey" if "survey" in reason or "map" in reason else "walk" if "loop" in reason or "movement" in reason else "look" if "look" in reason else "compound" if "compound" in reason else "menu_toggle"
    d={"id":uuid.uuid4().hex,"lesson":lesson,"reason":reason,"context":context,
       "reference":LESSONS[0]["reference"],"resolution":"pending_review"}
    with QUEUE.open("a",encoding="utf8") as f:f.write(json.dumps(d)+"\n")
def send_toggle():
    _,pid=window()
    if not listener_matches(pid):raise RuntimeError("OSC unavailable")
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as s:
        menu_once(lambda p:s.sendto(p,("127.0.0.1",9000)))
def calibrate():
    g=image()
    send_toggle()
    time.sleep(.25)
    m=image()
    separation=distance(g,m)
    if separation<.045:
        ask_gpt("menu calibration has insufficient visual separation",{"separation":separation})
        raise RuntimeError("Separated menu not observed; stop")
    BASE.mkdir(exist_ok=True)
    np.savez_compressed(TEMPLATE,game=g,menu=m,created=time.time())
    print(json.dumps({"calibration":"pending_teacher_confirmation","separation":separation}))
def drill(cycles):
    if not 1<=cycles<=5:raise ValueError("bounded cycles")
    data=np.load(TEMPLATE,allow_pickle=False)
    if not 0<=time.time()-float(data["created"])<900:raise RuntimeError("calibration stale")
    g,m=data["game"],data["menu"]
    verified=unknown=0;start=time.monotonic()
    records=[]
    for _ in range(cycles*2):
        before=image()
        state,s0=classify(before,g,m)
        if state=="unknown":
            ask_gpt("unknown screen before action",s0);break
        pred="gameplay" if state=="quick_menu" else "quick_menu"
        send_toggle()
        time.sleep(.25)
        after=image()
        actual,s1=classify(after,g,m)
        grade="matched" if pred==actual else "unverified" if actual=="unknown" else "mismatch"
        record={"source":"tool_live","observer":"wgc_calibrated_visual","id":uuid.uuid4().hex,"action":"osc_quick_menu_toggle",
           "before":state,"predicted":pred,"actual":actual,"grade":grade,"capture_before_after":True,"live_motion":False,"input_sent":True,"scores":s1,"record":"observer_verdict"}
        append(record);records.append(record)
        if grade!="matched":
            unknown+=1;ask_gpt("prediction mismatch, stop instead of retry",{"expected":pred,"actual":actual,**s1});break
        verified+=1
    print(json.dumps({"attempts":len(records),"matched":verified,"other":unknown,"elapsed_s":round(time.monotonic()-start,3),"last":records[-1]["actual"] if records else "unknown"}))
def look_drill(cycles=2):
    from vision_motion import flow
    from live_replay import digital_look_once
    if not 1<=cycles<=3:raise ValueError("bounded look drill")
    data=np.load(TEMPLATE,allow_pickle=False)
    if not 0<=time.time()-float(data["created"])<900:raise RuntimeError("calibration stale")
    g,m=data["game"],data["menu"];role,_=classify(image(),g,m)
    if role!="gameplay":
        if role!="quick_menu":ask_gpt("unknown screen before look",{});return
        send_toggle();time.sleep(.25)
        role,score=classify(image(),g,m)
        record={"source":"tool_live","observer":"wgc_calibrated_visual","id":uuid.uuid4().hex,"action":"osc_quick_menu_toggle","before":"quick_menu","predicted":"gameplay","actual":role,"grade":"matched" if role=="gameplay" else "unverified","capture_before_after":True,"live_motion":False,"input_sent":True,"scores":score,"record":"observer_verdict"}
        append(record)
        if role!="gameplay":ask_gpt("menu close uncertain",score);return
    def hi():
        f,_,_=collect(3,size=(320,240))
        return np.median(np.stack(f),axis=0).astype(np.float32)
    results=[];start=time.monotonic()
    for i in range(cycles*2):
        direction="left" if i%2==0 else "right"
        before=hi();baseline=hi()
        if flow(before,baseline)["direction"]!="stationary":
            ask_gpt("baseline not stationary or texture insufficient",{});break
        _,pid=window()
        if not listener_matches(pid):break
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
            digital_look_once(lambda p:sock.sendto(p,("127.0.0.1",9000)),direction)
        after=hi();still=hi()
        found=flow(baseline,after);stop=flow(after,still)
        expected="look_"+direction;actual=found["direction"]
        matched=actual==expected and stop["direction"]=="stationary"
        record={"source":"tool_live","observer":"wgc_feature_flow","id":uuid.uuid4().hex,"action":"osc_look_button_"+direction,"before":"gameplay","predicted":expected,"actual":actual,"grade":"matched" if matched else "unverified","capture_before_after":True,"live_motion":False,"view_rotation":True,"input_sent":True,"scores":found,"stop":stop,"record":"observer_verdict"}
        append(record);results.append(record)
        if not matched:
            ask_gpt("look direction or stop not verified",{"expected":expected,"flow":found,"stop":stop});break
    print(json.dumps({"attempts":len(results),"matched":sum(x["grade"]=="matched" for x in results),"elapsed_s":round(time.monotonic()-start,3),"results":[{"action":x["action"],"grade":x["grade"],"flow":x["scores"],"stop":x["stop"]} for x in results]}))
def main():
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("list","calibrate","drill","look-drill"));p.add_argument("--cycles",type=int,default=3)
    p.add_argument("--private-solo",action="store_true");p.add_argument("--owner-present",action="store_true");p.add_argument("--gameplay-visible",action="store_true");p.add_argument("--teacher-confirmed",action="store_true")
    a=p.parse_args()
    if a.mode=="list":print(json.dumps(LESSONS));return
    if not (a.private_solo and a.owner_present):p.error("fresh isolated session / owner present required")
    if a.mode=="calibrate":
        if not a.gameplay_visible:p.error("fresh teacher-observed gameplay required")
        calibrate()
    elif a.teacher_confirmed:
        if a.mode=="look-drill":look_drill(a.cycles)
        else:drill(a.cycles)
    else:p.error("confirm teacher-observed calibration before drilling")
if __name__=="__main__":main()
