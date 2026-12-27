"""Local model start/stop for the companion only. Do not stop existing services."""
from core import *
import ctypes, importlib.util, subprocess
HOME=pathlib.Path.home()
BASE=HOME/'muse-glimmer-1.5-30b'
ENGINE=BASE/'llama-b13489'/'llama-server.exe'
METRICS=HOME/'stackchan-mic-local'/'StackChan-HostMetrics.py'
def metrics():
    spec=importlib.util.spec_from_file_location('hostmetrics',METRICS);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    return m
def memory(s,m):
    mem=m.Mem();mem.length=ctypes.sizeof(mem)
    if not m.k.GlobalMemoryStatusEx(ctypes.byref(mem)):raise RuntimeError('cannot check DRAM')
    m.pdh.PdhCollectQueryData(s.query)
    v=[x for _,x in s.data(s.vram,True) if x>=0]
    if not v or not s.capacity:raise RuntimeError('cannot check GPU dedicated memory')
    return mem.avail/2**30,s.capacity/2**30,(s.capacity-sum(v))/2**30
def ready(port):
    try:local_request(port,'/health',timeout=1,cap=4096);return True
    except Exception:return False
def launch_muse(cancel=None):
    if ready(23865):return None
    m=metrics();s=m.Sampler()
    try:
        time.sleep(.2);dram,cap,gpu=memory(s,m)
        size=(BASE/'Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf').stat().st_size/2**30
        print(f'Preflight DRAM free {dram:.2f} GiB; GPU dedicated {cap:.2f} GiB / free {gpu:.2f} GiB',flush=True)
        if dram<3.5 or gpu<size+1.3:raise RuntimeError('Insufficient memory headroom; do not load Muse while VRChat runs')
        cmd=[str(ENGINE),'-m',str(BASE/'Muse-Glimmer-1.5-30B-Uncensored-IQ3_XXS.gguf'),'--host','127.0.0.1','--port','23865','-c','1536','-np','1','--jinja','-ngl','99','-fa','on']
        p=subprocess.Popen(cmd,cwd=ENGINE.parent,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        try:
            t=time.monotonic()
            while time.monotonic()-t<120:
                if cancel is not None and cancel.is_set():raise RuntimeError("session cancelled")
                if p.poll() is not None:raise RuntimeError(f'Muse exited {p.returncode}')
                dram,cap,gpu=memory(s,m)
                if dram<1.5 or gpu<.25:raise RuntimeError('memory guard stopped Muse')
                if ready(23865):
                    print(f'Muse ready in {time.monotonic()-t:.1f}s',flush=True);return p
                time.sleep(.6)
            raise RuntimeError('Muse startup timeout')
        except BaseException:
            if p.poll() is None:p.terminate();p.wait(timeout=8)
            raise
    finally:s.close()
def launch_vision(cancel=None):
    if ready(23866):return None
    m=metrics();s=m.Sampler();p=None
    try:
        ram,cap,gpu=memory(s,m)
        if ram<3.5:raise RuntimeError('VLM requires at least 3.5 GiB free DRAM')
        root=HOME/'Qwen3-VL-K16'
        cmd=[str(ENGINE),'-m',str(root/'Qwen3VL-2B-Instruct-Q4_K_M.gguf'),'--mmproj',str(root/'mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf'),'--host','127.0.0.1','--port','23866','-c','3072','-np','1','-t','4','-ngl','0','--no-mmproj-offload','--alias','k16-vlm']
        p=subprocess.Popen(cmd,cwd=ENGINE.parent,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        for _ in range(45):
            if cancel is not None and cancel.is_set():raise RuntimeError('session cancelled')
            if p.poll() is not None:raise RuntimeError('VLM exited')
            ram,cap,gpu=memory(s,m)
            if ram<1.3:raise RuntimeError('VLM memory guard')
            if ready(23866):return p
            time.sleep(1)
        raise RuntimeError('VLM startup timeout')
    except BaseException:
        stop_owned(p);raise
    finally:s.close()
def stop_owned(p):
    if p is not None and p.poll() is None:
        p.terminate()
        try:p.wait(timeout=10)
        except subprocess.TimeoutExpired:p.kill();p.wait(timeout=5)
def smoke():
    p=None;watch=None;stop=threading.Event()
    try:
        p=launch_muse()
        if p:
            def monitor():
                m=metrics();s=m.Sampler()
                try:
                    while not stop.wait(.7):
                        try:dram,cap,gpu=memory(s,m)
                        except Exception:continue
                        if dram<1.5 or gpu<.25:
                            print('Memory guard during inference',flush=True);stop_owned(p);return
                finally:s.close()
            watch=threading.Thread(target=monitor,daemon=True);watch.start()
        b=Brain();l=Learner();g=Guard(l);o=Observation()
        for q in ('こんにちは！','冬の秋葉原で何を見たい？'):
            start=time.monotonic();p0=b.plan(q,o,'conversation',g.allowed(o,'conversation'),l.ranking('unknown','conversation',g.allowed(o,'conversation')))
            p0=g.validate(p0,o,'conversation')
            print(json.dumps({'action':p0.action,'reply':p0.reply,'seconds':round(time.monotonic()-start,2)},ensure_ascii=False),flush=True)
            if p0.action!='reply' or not p0.reply:raise RuntimeError('Muse did not produce a valid reply')
            if p0.reply:
                t=time.monotonic();wav=b.tts(p0.reply);print(f'TTS {len(wav)} bytes {time.monotonic()-t:.2f}s',flush=True)
        l.close()
    finally:
        stop.set()
        if watch:watch.join(timeout=2)
        stop_owned(p)
        print('Owned Muse process stopped (existing services preserved).',flush=True)
if __name__=='__main__':smoke()
