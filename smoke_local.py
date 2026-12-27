import io,pathlib,time,json,wave
from core import *
from audio import ASR,decode_wav
root=pathlib.Path.home()/'vrc-private-captions'
b=Brain();a=ASR();result={}
for name,lang in [('fixture-ja-original.wav','ja'),('fixture-en-jfk.wav','en')]:
    try:
        start=time.monotonic();x,hz=decode_wav((root/name).read_bytes());text=a.transcribe(x,hz,lang)
        result[name]={'chars':len(text),'seconds':round(time.monotonic()-start,3),'nonempty':bool(text)}
    except Exception as e:result[name]={'error':type(e).__name__+': '+clean(str(e),180)}
try:
    start=time.monotonic();data=b.tts('こんにちは。ミューズです。音声テストをしています。');tts_time=time.monotonic()-start
    x,hz=decode_wav(data);begin=time.monotonic();text=a.transcribe(x,hz,'ja')
    result['tts_asr']={'tts_seconds':round(tts_time,3),'asr_seconds':round(time.monotonic()-begin,3),'duration_seconds':round(len(x)/hz,3),'chars':len(text),'nonempty':bool(text),'contains_muse':any(s in text for s in ('ミューズ','ミュース','Muse'))}
except Exception as e:result['tts_asr']={'error':type(e).__name__+': '+clean(str(e),180)}
try:
    start=time.monotonic();p=b.plan('こんにちは。今日は何をしようか？',Observation(),'conversation',{'reply','wait','observe','stop'},[])
    result['muse']={'wall_seconds':round(time.monotonic()-start,3),'action':p.action,'reply_chars':len(p.reply),'nonempty':bool(p.reply)}
except Exception as e:result['muse']={'error':type(e).__name__}
print(json.dumps(result,ensure_ascii=False,indent=2))
