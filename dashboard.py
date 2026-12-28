"""Read-only loopback dashboard for model-free VRChat training. No live control."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,pathlib,urllib.parse,time,html,ipaddress
from classical_agent import scenario,skill_steps,TASKS
from map_preview import summarize as map_summary,feature_payload,cloud_preview,vision_preview
ROOT=pathlib.Path(__file__).resolve().parent
PROGRESS=ROOT/"training-runs/hour-20261227-1752-r2/progress.json"
def read_progress():
    try:
        d=json.loads(PROGRESS.read_text(encoding="utf-8"))
        keep=("state","elapsed_seconds","batches","training_episodes","training_successes","candidate_improvements","nav","neutral_cases","manual_recovery_required","admission_cases","avatar_cases")
        return {k:d[k] for k in keep if k in d}
    except (FileNotFoundError,PermissionError,ValueError):return {"state":"unavailable"}
def real_summary():
    try:
        d=json.loads((ROOT/"results"/"real-observed-policy.json").read_text(encoding="utf-8-sig"))
        return {k:d[k] for k in ("events","verified","unknown","caution","live_motion")}
    except (FileNotFoundError,PermissionError,ValueError,KeyError):return {"events":0,"verified":0,"unknown":0,"caution":0,"live_motion":False}
def tool_replay_summary():
    try:
        rows=[json.loads(x) for x in (ROOT/"training-runs/live-replay-evidence.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        trials={}
        for x in rows:
            if x.get("source")=="tool_live" and x.get("id") and x.get("input_sent"):
                trials[x["id"]]=x
        results=list(trials.values())
        return {"attempts":len(results),"matched":sum(x.get("grade")=="matched" for x in results),
                "unknown":sum(x.get("grade")=="unverified" for x in results),
                "mismatch":sum(x.get("grade")=="mismatch" for x in results),
                "automatic_capture":sum(bool(x.get("capture_before_after")) for x in results),
                "items":[{k:x.get(k) for k in ("action","before","predicted","actual","grade")} for x in results[-10:]]}
    except (FileNotFoundError,PermissionError,ValueError):return {"attempts":0,"matched":0,"unknown":0,"mismatch":0,"automatic_capture":0,"items":[]}
def evidence_list():
    evidence=[]
    for name in ("live-gui-20261227.json","live-gui-search-20261227.json","live-gui-home-20261227.json","live-gui-avatar-20261227.json"):
        try:
            obj=json.loads((ROOT/"results"/name).read_text(encoding="utf-8-sig"))
            evidence.extend([{"task":x.get("task",""),"result":x.get("observed",x.get("outcome","")),"lesson":x.get("lesson","")} for x in obj.get("verified",obj.get("observations",[]))])
        except (FileNotFoundError,PermissionError,ValueError):pass
    return evidence
def agent_summary():
    try:
        p=ROOT/"training-runs"/"agent-readiness.json"
        age=time.time()-p.stat().st_mtime
        d=json.loads(p.read_text(encoding="utf-8"))
        if not 0<=age<=86400:return {"state":"NO_RECENT_CHECK","live_motion_authorized":False}
        return {"state":d.get("state","WAIT_HANDOFF"),"base_ready_at_check":d.get("base_ready") is True,"age_s":round(age,1),"live_motion_authorized":False,"input_sent":False}
    except (OSError,ValueError,TypeError):return {"state":"NO_RECENT_CHECK","live_motion_authorized":False}
def autonomy_summary():
    try:
        d=json.loads((ROOT/'training-runs'/'autonomy-status.json').read_text(encoding='utf-8'))
        age=time.time()-float(d['updated'])
        state=d.get('state','UNKNOWN')
        if age<0 or (state in ('RUNNING','TEACHING','RELOCALIZING','OBSTACLE_CANDIDATE') and age>25):state='STALE'
        return {'state':state,'verified_steps':d.get('verified_steps',0),'last_action':d.get('last_action'),'reason':d.get('reason'),'age_s':round(age,1),'places':d.get('places',0),'recovered':d.get('recoveries',d.get('recovered',0)),'location_mode':d.get('location_mode'),'feature_ids':d.get('feature_ids',0),'requested_steps':d.get('requested_steps'),'command_offset':d.get('command_offset'),'predicted_offset':d.get('predicted_offset'),'blocked_candidates':d.get('blocked_candidates',0),'metric':False}
    except (OSError,ValueError,TypeError,KeyError):return {'state':'NOT_STARTED','verified_steps':0}
def identity_summary():
    try:
        import numpy as np
        paths=list((ROOT/'training-runs').glob('identity-*.npz'))
        if not paths:return {'places':[],'edges':[],'feature_ids':0}
        p=max(paths,key=lambda x:x.stat().st_mtime)
        with np.load(p,allow_pickle=False) as z:
            d=json.loads(str(z['meta']))
        ids={k:k[:12] for k,_ in d['places'][:24]}
        return {'places':[{'id':ids[k],'templates':n} for k,n in d['places'][:24]],'edges':[{'source':ids[a],'target':ids[b],'movement':c} for a,b,c in d['edges'][-80:] if a in ids and b in ids],'feature_ids':d['serial'],'metric':False}
    except (OSError,ValueError,TypeError,KeyError,IndexError):return {'places':[],'edges':[],'feature_ids':0}
def mesh_preview():
    # Only the explicit synthetic demo is served for now. Never claim live scan.
    try:
        p=ROOT/"training-runs"/"mesh-preview.json"
        if p.stat().st_size>2_000_000:return None
        d=json.loads(p.read_text(encoding="utf-8"))
        if d.get("source")!="synthetic_calibrated_depth_demo" or not d.get("camera"):return None
        if len(d.get("vertices",[]))>20000 or len(d.get("faces",[]))>40000:return None
        return d
    except (OSError,ValueError,TypeError):return None
def snapshot():
    return {"version":"0.12.0","agent":agent_summary(),"autonomy":autonomy_summary(),"identity":identity_summary(),"live_motion":False,"model_free":True,"progress":read_progress(),"real":real_summary(),"tool_replay":tool_replay_summary(),"evidence":evidence_list(),"skills":[{"id":k,"title":v[1]} for k,v in TASKS.items()],"scenarios":{k:scenario(k) for k in ("clear","cliff","avatar","stale","unknown","shop","public")},"procedures":{k:skill_steps(k) for k in TASKS}}
def document(data):
    t=(ROOT/"dashboard.html").read_text(encoding="utf-8-sig")
    # JSON is data, not executable source; escape HTML tag delimiters.
    j=json.dumps(data,ensure_ascii=False).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    return t.replace("__INITIAL_JSON__",j)
PRIVATE_V4=(ipaddress.ip_network("10.0.0.0/8"),ipaddress.ip_network("172.16.0.0/12"),ipaddress.ip_network("192.168.0.0/16"))
def lan_config(ip,cidr):
    addr=ipaddress.IPv4Address(ip);net=ipaddress.IPv4Network(cidr,strict=True)
    if not any(addr in n and net.subnet_of(n) for n in PRIVATE_V4) or addr not in net or net.prefixlen<16 or addr in (net.network_address,net.broadcast_address):
        raise ValueError("LAN mode requires specific RFC1918 IP and directly connected subnet")
    return str(addr),net
def allowed_client(host,client,bind,network):
    hosts={bind+":8765"}
    if bind=="127.0.0.1":hosts.add("localhost:8765")
    try:addr=ipaddress.IPv4Address(client)
    except ValueError:return False
    return host in hosts and addr in network
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Binding and Host validation restrict access to this machine.
        if not allowed_client(self.headers.get("Host"),self.client_address[0],self.server.server_address[0],self.server.allowed_network):
            self.send_error(403);return
        path=urllib.parse.urlsplit(self.path)
        if path.path=="/":
            self.output(document(snapshot()).encode("utf-8"),"text/html; charset=utf-8")
        elif path.path=="/map":
            self.output((ROOT/"map-preview.html").read_bytes(),"text/html; charset=utf-8")
        elif path.path=="/mesh":
            self.output((ROOT/"mesh-preview.html").read_bytes(),"text/html; charset=utf-8")
        elif path.path=="/api/mesh":
            mesh=mesh_preview()
            if mesh is None:self.send_error(503)
            else:self.output(json.dumps(mesh,allow_nan=False).encode(),"application/json")
        elif path.path=="/api/map":
            self.output(json.dumps(map_summary(),ensure_ascii=False).encode(),"application/json")
        elif path.path=="/api/cloud":
            payload=cloud_preview(ROOT/"training-runs");payload["protocol"]="cloud-v2";self.output(json.dumps(payload,ensure_ascii=False).encode(),"application/json")
        elif path.path=="/api/identity":
            self.output(json.dumps(identity_summary(),allow_nan=False).encode(),"application/json")
        elif path.path=="/api/autonomy":
            self.output(json.dumps(autonomy_summary()).encode(),"application/json")
        elif path.path=="/api/agent":
            self.output(json.dumps(agent_summary()).encode(),"application/json")
        elif path.path=="/api/vision":
            self.output(json.dumps(vision_preview(),allow_nan=False).encode(),"application/json")
        elif path.path=="/api/features":
            try:
                q=urllib.parse.parse_qs(path.query,strict_parsing=True)
                if set(q)!={"survey","frame"} or any(len(v)!=1 for v in q.values()):raise ValueError("bad query")
                result=feature_payload(int(q["survey"][0]),int(q["frame"][0]))
                self.output(json.dumps(result).encode(),"application/json")
            except (ValueError,OSError,KeyError,IndexError,TypeError):self.send_error(400)
        elif path.path=="/api/state":
            self.output(json.dumps({"autonomy":autonomy_summary(),"identity":identity_summary(),"progress":read_progress(),"real":real_summary(),"tool_replay":tool_replay_summary(),"evidence":evidence_list(),"live_motion":False},ensure_ascii=False).encode(),"application/json")
        else:self.send_error(404)
    def do_POST(self):self.send_error(405)
    def output(self,body,mode):
        self.send_response(200);self.send_header("Content-Type",mode);self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff");self.send_header("Content-Security-Policy","default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src data:");self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--snapshot",action="store_true");p.add_argument("--lan-ip");p.add_argument("--lan-cidr");a=p.parse_args()
    if a.snapshot:
        (ROOT/"dashboard-snapshot.html").write_text(document(snapshot()),encoding="utf-8")
    else:
        if bool(a.lan_ip)!=bool(a.lan_cidr):p.error("LAN IP and subnet are both required")
        bind,network=lan_config(a.lan_ip,a.lan_cidr) if a.lan_ip else ("127.0.0.1",ipaddress.ip_network("127.0.0.0/8"))
        srv=ThreadingHTTPServer((bind,8765),Handler);srv.allowed_network=network
        print("Read-only dashboard:",bind, "allowed subnet:",network,flush=True)
        srv.serve_forever()
