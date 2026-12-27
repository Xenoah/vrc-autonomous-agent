"""Supervised, one-action live VRChat rehearsal. No LLM, no raw input hooks.
Teacher observations and actual tool execution are distinct. No automatic
movement, public interaction, or target selection; fail closed on capture loss.
"""
from pathlib import Path
import argparse, datetime, json, socket, struct, time, re, subprocess, uuid
import numpy as np
ROOT=Path(__file__).resolve().parent
RESULT=ROOT/"training-runs"/"live-replay-evidence.jsonl"
def normalize(image):
    from PIL import Image
    return np.asarray(image.convert("L").resize((160,120),Image.Resampling.BILINEAR),dtype=np.float32)/255
def descriptor(image):
    a=normalize(image)
    if not np.isfinite(a).all() or float(a.std())<.025:
        raise ValueError("blank capture")
    # Center scene samples; omit fixed HUD and window borders.
    return a[20:110,20:140]
def structural_change(before,after):
    d=np.abs(before-after)
    # Median block change discounts small animation regions, rather than treating
    # blinking RGB avatar pixels as camera motion.
    h,w=d.shape
    blocks=d[:h//10*10,:w//10*10].reshape(h//10,10,w//10,10).mean((1,3))
    return {"median_block_change":round(float(np.median(blocks)),5),
            "changed_block_fraction":round(float(np.mean(blocks>.07)),5),
            "observable_change":bool(np.mean(blocks>.07)>=.30)}
ROLE_WORDS={
 "quick_menu":{"quick menu","quickmenu","launch pad","launchpad","クイックメニュー"},
 "gameplay":{"gameplay","world view","in world","ワールド画面"},
 "world_browser":{"worlds","world browser","ワールド"},
 "avatar_menu":{"avatars","avatar menu","アバター"},
 "unknown":set()}
def classify_role(labels):
    words={x.strip().casefold() for x in labels}
    hits=[r for r,v in ROLE_WORDS.items() if v&words]
    return hits[0] if len(hits)==1 else "unknown"
def grade(expected, observed, capture_ok, source):
    if source not in ("skydive_teacher","tool_live"):raise ValueError("unknown source")
    if not capture_ok or observed=="unknown":return "unverified"
    if observed==expected:return "matched"
    return "mismatch"
def append(record):
    RESULT.parent.mkdir(parents=True,exist_ok=True)
    with RESULT.open("a",encoding="utf-8") as f:
        f.write(json.dumps(record,ensure_ascii=False)+"\n")
def osc_string(s):
    b=s.encode()+b"\0";return b+b"\0"*((-len(b))%4)
def packet(value):
    if type(value)!=int or value not in (0,1):raise ValueError("invalid button")
    return osc_string("/input/QuickMenuToggleRight")+osc_string(",i")+struct.pack(">i",value)
def menu_once(sender,wait=time.sleep):
    # Toggle once. Reset the button before and after. Never send movement axes.
    for _ in range(3):sender(packet(0))
    try:
        sender(packet(1));wait(.10)
    finally:
        for _ in range(3):sender(packet(0));wait(.03)
def look_packet(value):
    if type(value)!=float or value not in (-0.25,0.0,0.25):raise ValueError("invalid look axis")
    return osc_string("/input/LookHorizontal")+osc_string(",f")+struct.pack(">f",value)
def look_once(sender,direction,wait=time.sleep):
    if direction not in ("left","right"):raise ValueError("bad direction")
    for _ in range(3):sender(look_packet(0.0))
    try:
        sender(look_packet(0.25 if direction=="right" else -0.25));wait(.22)
    finally:
        for _ in range(5):sender(look_packet(0.0));wait(.04)
def digital_look_packet(direction,value):
    if direction not in ("left","right") or type(value)!=int or value not in (0,1):raise ValueError("invalid look button")
    return osc_string("/input/Look"+direction.capitalize())+osc_string(",i")+struct.pack(">i",value)
def digital_look_once(sender,direction,wait=time.sleep):
    for _ in range(3):sender(digital_look_packet(direction,0))
    try:
        sender(digital_look_packet(direction,1));wait(.15)
    finally:
        for _ in range(5):sender(digital_look_packet(direction,0));wait(.04)
def window():
    import ctypes
    from ctypes import wintypes
    if not hasattr(ctypes,"windll"):raise RuntimeError("Windows required")
    u=ctypes.windll.user32
    u.FindWindowW.argtypes=[wintypes.LPCWSTR,wintypes.LPCWSTR]
    u.FindWindowW.restype=wintypes.HWND
    hwnd=u.FindWindowW(None,"VRChat")
    if not hwnd or u.IsIconic(hwnd) or not u.IsWindowVisible(hwnd):
        raise RuntimeError("VRChat window hidden or unavailable")
    pid=wintypes.DWORD()
    u.GetWindowThreadProcessId(hwnd,ctypes.byref(pid))
    if not pid.value:raise RuntimeError("Window PID unknown")
    return hwnd,pid.value
def listener_matches(pid):
    raw=subprocess.check_output(["netstat","-ano","-p","udp"],text=True,errors="replace",timeout=8)
    return any(re.search(r":9000\s+\S+\s+"+str(pid)+r"\s*$",line) for line in raw.splitlines())
def snap(hwnd):
    from PIL import ImageGrab
    # No desktop-wide fallback: only the explicitly selected VRChat window.
    im=ImageGrab.grab(window=hwnd)
    if im.width<320 or im.height<240:raise ValueError("capture too small")
    return descriptor(im)
def probe():
    hwnd,pid=window()
    if not listener_matches(pid):raise RuntimeError("VRChat OSC port 9000 not verified")
    before=snap(hwnd)
    time.sleep(.15)
    baseline=snap(hwnd)
    stability=structural_change(before,baseline)
    if stability["observable_change"]:raise RuntimeError("scene moving before input")
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        menu_once(lambda p:sock.sendto(p,("127.0.0.1",9000)))
    time.sleep(.35)
    after=snap(hwnd)
    delta=structural_change(baseline,after)
    # Pixel change alone is not evidence that the desired semantic menu opened.
    result={"source":"tool_live","time":datetime.datetime.now().astimezone().isoformat(),
            "action":"osc_quick_menu_toggle","predicted":"quick_menu",
            "actual":"unknown","grade":"unverified",
            "capture_before_after":True,"input_sent":True,
            "baseline":stability,"visual_comparison":delta,"live_motion":False}
    append(result)
    return result
def supervised_menu(before="gameplay"):
    # Explicit supervised mode: a fresh Skydive observation substitutes only
    # for the human observation, not for automatic capture or movement safety.
    # The tool performs the official one-shot menu input; no motion is allowed.
    if before not in ("gameplay","quick_menu"):raise ValueError("unknown initial role")
    hwnd,pid=window()
    if not listener_matches(pid):raise RuntimeError("VRChat OSC port 9000 not verified")
    record={"source":"tool_live","observer":"skydive_supervised",
            "id":uuid.uuid4().hex,"time":datetime.datetime.now().astimezone().isoformat(),
            "action":"osc_quick_menu_toggle","before":before,
            "predicted":"quick_menu" if before=="gameplay" else "gameplay","actual":"unknown","grade":"unverified",
            "capture_before_after":False,"live_motion":False,"input_sent":False}
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        menu_once(lambda p:sock.sendto(p,("127.0.0.1",9000)))
    record["input_sent"]=True
    append(record)
    return record
def supervised_look(direction,digital=False):
    hwnd,pid=window()
    if not listener_matches(pid):raise RuntimeError("VRChat OSC port 9000 not verified")
    record={"source":"tool_live","observer":"skydive_supervised",
            "id":uuid.uuid4().hex,"time":datetime.datetime.now().astimezone().isoformat(),
            "action":("osc_look_button_" if digital else "osc_look_")+direction,"before":"gameplay",
            "predicted":"look_"+direction,"actual":"unknown","grade":"unverified",
            "capture_before_after":False,"live_motion":False,"view_rotation":True,"input_sent":False}
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sock:
        (digital_look_once if digital else look_once)(lambda p:sock.sendto(p,("127.0.0.1",9000)),direction)
    record["input_sent"]=True
    append(record)
    return record
def supervised_result(attempt,observed):
    if observed not in ("quick_menu","gameplay","look_left","look_right","unknown"):raise ValueError("unsupported state")
    rows=[json.loads(line) for line in RESULT.read_text(encoding="utf-8").splitlines() if line.strip()]
    match=[r for r in rows if r.get("id")==attempt]
    if len(match)!=1 or match[0].get("observer")!="skydive_supervised" or not match[0].get("input_sent"):
        raise ValueError("unknown or already evaluated attempt")
    old=match[0]
    age=(datetime.datetime.now().astimezone()-datetime.datetime.fromisoformat(old["time"])).total_seconds()
    if not 0<=age<=180:raise ValueError("stale observation")
    result=dict(old,actual=observed,grade=grade(old["predicted"],observed,True,"tool_live"),record="observer_verdict")
    append(result)
    return result
def main():
    p=argparse.ArgumentParser();cmd=p.add_subparsers(dest="command",required=True)
    t=cmd.add_parser("teach");t.add_argument("--action",required=True);t.add_argument("--predicted",required=True);t.add_argument("--observed",required=True)
    o=cmd.add_parser("observe")
    r=cmd.add_parser("probe-menu");r.add_argument("--private-solo",action="store_true");r.add_argument("--owner-present",action="store_true");r.add_argument("--gameplay-visible",action="store_true");r.add_argument("--quick-menu-visible",action="store_true")
    r.add_argument("--skydive-observer",action="store_true",help="Human supervised menu probe only; not automatic visual verification")
    v=cmd.add_parser("supervised-result");v.add_argument("--id",required=True);v.add_argument("--observed",required=True,choices=("quick_menu","gameplay","look_left","look_right","unknown"))
    l=cmd.add_parser("probe-look");l.add_argument("--direction",required=True,choices=("left","right"));l.add_argument("--digital",action="store_true");l.add_argument("--private-solo",action="store_true");l.add_argument("--owner-present",action="store_true");l.add_argument("--gameplay-visible",action="store_true")
    a=p.parse_args()
    if a.command=="teach":
        d={"source":"skydive_teacher","action":a.action,"predicted":a.predicted,"actual":a.observed,"grade":grade(a.predicted,a.observed,True,"skydive_teacher"),"time":datetime.datetime.now().astimezone().isoformat()};append(d)
    elif a.command=="observe":
        hwnd,pid=window();a=snap(hwnd);d={"capture_ok":True,"osc_listener":listener_matches(pid),"descriptor_shape":list(a.shape),"input_sent":False}
    elif a.command=="probe-look":
        if not (a.private_solo and a.owner_present and a.gameplay_visible):p.error("Fresh supervised gameplay required")
        d=supervised_look(a.direction,a.digital)
    elif a.command=="supervised-result":
        d=supervised_result(a.id,a.observed)
    else:
        if not (a.private_solo and a.owner_present and (a.gameplay_visible != a.quick_menu_visible)):p.error("Private solo, owner present, and exactly one fresh screen role required")
        if a.quick_menu_visible and not a.skydive_observer:p.error("Closing menu requires human-observed Quick Menu")
        d=supervised_menu("quick_menu" if a.quick_menu_visible else "gameplay") if a.skydive_observer else probe()
    print(json.dumps(d,ensure_ascii=True))
if __name__=="__main__":main()
