"""Read-only loopback dashboard for model-free VRChat training. No live control."""
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
import json,pathlib,urllib.parse,time,html
from classical_agent import scenario,skill_steps,TASKS
ROOT=pathlib.Path(__file__).parent
PROGRESS=ROOT/"training-runs/hour-20261227-1752-r2/progress.json"
def read_progress():
    try:
        d=json.loads(PROGRESS.read_text(encoding="utf-8"))
        keep=("state","elapsed_seconds","batches","training_episodes","training_successes","candidate_improvements","nav","neutral_cases","manual_recovery_required","admission_cases","avatar_cases")
        return {k:d[k] for k in keep if k in d}
    except (FileNotFoundError,PermissionError,ValueError):return {"state":"unavailable"}
def snapshot():
    evidence=[]
    for name in ("live-gui-20261227.json","live-gui-search-20261227.json"):
        try:
            obj=json.loads((ROOT/"results"/name).read_text(encoding="utf-8-sig"))
            evidence.extend([{"task":x.get("task",""),"result":x.get("observed",x.get("outcome","")),"lesson":x.get("lesson","")} for x in obj.get("verified",obj.get("observations",[]))])
        except (FileNotFoundError,PermissionError,ValueError):pass
    return {"version":"0.5","live_motion":False,"model_free":True,"progress":read_progress(),"evidence":evidence,"skills":[{"id":k,"title":v[1]} for k,v in TASKS.items()],"scenarios":{k:scenario(k) for k in ("clear","cliff","avatar","stale","unknown","shop","public")},"procedures":{k:skill_steps(k) for k in TASKS}}
def document(data):
    t=(ROOT/"dashboard.html").read_text(encoding="utf-8-sig")
    # JSON is data, not executable source; escape HTML tag delimiters.
    j=json.dumps(data,ensure_ascii=False).replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    return t.replace("__INITIAL_JSON__",j)
class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        # Binding and Host validation restrict access to this machine.
        if self.headers.get("Host") not in ("127.0.0.1:8765","localhost:8765"):
            self.send_error(403);return
        path=urllib.parse.urlsplit(self.path)
        if path.path=="/":
            self.output(document(snapshot()).encode("utf-8"),"text/html; charset=utf-8")
        elif path.path=="/api/state":
            self.output(json.dumps({"progress":read_progress(),"live_motion":False},ensure_ascii=False).encode(),"application/json")
        else:self.send_error(404)
    def do_POST(self):self.send_error(405)
    def output(self,body,mode):
        self.send_response(200);self.send_header("Content-Type",mode);self.send_header("Content-Length",str(len(body)));self.send_header("Cache-Control","no-store");self.send_header("X-Content-Type-Options","nosniff");self.send_header("Content-Security-Policy","default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'; img-src data:");self.end_headers();self.wfile.write(body)
    def log_message(self,*args):pass
if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser();p.add_argument("--snapshot",action="store_true");a=p.parse_args()
    if a.snapshot:
        (ROOT/"dashboard-snapshot.html").write_text(document(snapshot()),encoding="utf-8")
    else:ThreadingHTTPServer(("127.0.0.1",8765),Handler).serve_forever()

