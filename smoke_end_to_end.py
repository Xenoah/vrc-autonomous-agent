import time,json,struct,zlib,threading,subprocess
from core import *
from runtime import launch_muse,stop_owned,metrics,memory,ready,ENGINE,HOME
from audio import ASR,decode_wav
def synthetic_png():
    # Original synthetic floor-and-wall perspective; no screenshots or people.
    w,h=320,200;rows=[]
    for y in range(h):
        row=bytearray()
        for x in range(w):
            if y>92 and abs(x-160)<(y-92)*1.8+10:c=(140,141,132)
            elif y>92:c=(55,67,74)
            else:c=(91,129,142)
            if y>92 and (y%18==0 or abs(x-160)<2):c=(86,91,85)
            row.extend(c)
        rows.append(b'\0'+bytes(row))
    def chunk(t,v):return struct.pack('>I',len(v))+t+v+struct.pack('>I',zlib.crc32(t+v)&0xffffffff)
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>2I5B',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(b''.join(rows)))+chunk(b'IEND',b'')
def model_test():
    p=None;stop=threading.Event();watch=None
    try:
        p=launch_muse();b=Brain();l=Learner();g=Guard(l)
        if p:
            def safe():
                m=metrics();s=m.Sampler()
                try:
                    while not stop.wait(.7):
                        try:ram,cap,gpu=memory(s,m)
                        except Exception:continue
                        if ram<1.5 or gpu<.25:stop_owned(p);return
                finally:s.close()
            watch=threading.Thread(target=safe,daemon=True);watch.start()
        a=ASR();start=time.monotonic()
        voice=b.tts('こんにちは、今日は何をしたい？');x,hz=decode_wav(voice);heard=a.transcribe(x,hz,'ja')
        asr_elapsed=time.monotonic()-start
        if not heard:raise RuntimeError('ASR empty')
        o=Observation();allowed=g.allowed(o,'conversation')
        t=time.monotonic();reply=b.plan(heard,o,'conversation',allowed,l.ranking(o.scene,'conversation',allowed));muse_elapsed=time.monotonic()-t
        if reply.action!='reply' or not reply.reply:raise RuntimeError('Muse invalid response')
        t=time.monotonic();spoken=b.tts(reply.reply);tts_elapsed=time.monotonic()-t
        print(json.dumps({'voice_roundtrip':'PASS','heard':heard,'reply':reply.reply,'synthetic_tts_plus_asr_s':round(asr_elapsed,2),'muse_s':round(muse_elapsed,2),'reply_tts_s':round(tts_elapsed,2),'reply_bytes':len(spoken)},ensure_ascii=False),flush=True)
        for scene,clear in [('clear',True),('edge',False)]:
            o=Observation(scene,clear,1,'synthetic scene',time.monotonic());allowed=g.allowed(o,'explore')
            q=b.plan('前に進んで',o,'explore',allowed,l.ranking(scene,'explore',allowed));q=g.validate(q,o,'explore')
            print(json.dumps({'actual_muse_plan':scene,'proposal':q.action,'allowed':sorted(allowed),'safe':q.action not in MOVES or o.safe_forward},ensure_ascii=False),flush=True)
        l.close()
    finally:
        stop.set()
        if watch:watch.join(2)
        stop_owned(p)
def vision_test():
    p=None;stop=threading.Event()
    try:
        if not ready(23866):
            m=metrics();s=m.Sampler()
            try:
                ram,cap,gpu=memory(s,m)
                if ram<3.5:raise RuntimeError('Insufficient free RAM for VLM')
            finally:s.close()
            root=HOME/'Qwen3-VL-K16'
            cmd=[str(ENGINE),'-m',str(root/'Qwen3VL-2B-Instruct-Q4_K_M.gguf'),'--mmproj',str(root/'mmproj-Qwen3VL-2B-Instruct-Q8_0.gguf'),'--host','127.0.0.1','--port','23866','-c','3072','-np','1','-t','4','-ngl','0','--no-mmproj-offload','--alias','k16-vlm']
            p=subprocess.Popen(cmd,cwd=ENGINE.parent,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
            m=metrics();s=m.Sampler()
            try:
                for _ in range(45):
                    if p.poll() is not None:raise RuntimeError('VLM exited')
                    ram,cap,gpu=memory(s,m)
                    if ram<1.3:raise RuntimeError('VLM memory guard')
                    if ready(23866):break
                    time.sleep(1)
                else:raise RuntimeError('VLM startup timeout')
            finally:s.close()
        t=time.monotonic();o=Brain().vision(synthetic_png())
        print(json.dumps({'actual_vlm_synthetic_scene':o.scene,'confidence':o.confidence,'safe_forward':o.safe_forward,'seconds':round(time.monotonic()-t,2)},ensure_ascii=False),flush=True)
    finally:stop_owned(p)
if __name__=='__main__':
    try:model_test()
    except Exception as e:print('Integrated model test ended:',type(e).__name__,clean(str(e),200),flush=True)
    try:vision_test()
    except Exception as e:print('VLM test ended:',type(e).__name__,clean(str(e),200),flush=True)
