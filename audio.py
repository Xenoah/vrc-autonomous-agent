import io, time, queue, threading, wave, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent/"deps"))
import numpy as np
import sounddevice as sd
from faster_whisper import WhisperModel

def decode_wav(data):
    with wave.open(io.BytesIO(data),'rb') as w:
        if w.getsampwidth()!=2:raise ValueError('PCM16 WAV required')
        hz=w.getframerate();ch=w.getnchannels();n=w.getnframes()
        if not 1<=ch<=2 or not 8000<=hz<=96000 or n/hz>20:raise ValueError('unsupported WAV')
        x=np.frombuffer(w.readframes(n),dtype='<i2').astype(np.float32).reshape(-1,ch)/32768
        return x.mean(axis=1),hz
def resample(x,hz):
    if hz==16000:return x.astype(np.float32)
    n=int(len(x)*16000/hz)
    return np.interp(np.arange(n)*hz/16000,np.arange(len(x)),x).astype(np.float32)
class ASR:
    def __init__(self):self.model=None
    def transcribe(self,x,hz,lang='ja'):
        if not len(x) or float(np.std(x))<.003:return ''
        if self.model is None:self.model=WhisperModel('Systran/faster-whisper-base',device='cpu',compute_type='int8',cpu_threads=4,local_files_only=True)
        segments,_=self.model.transcribe(resample(x,hz),language=None if lang=='auto' else lang,beam_size=1,condition_on_previous_text=False,vad_filter=False)
        return ' '.join(s.text.strip() for s in segments).strip()[:250]
def loopback_devices():
    try:
        import pyaudiowpatch as pa
        p=pa.PyAudio()
        try:return [(int(d['index']),d['name']) for d in p.get_loopback_device_info_generator() if d['maxInputChannels']>0]
        finally:p.terminate()
    except Exception:return []

def collect_frames(q,hz,stop,timeout):
    recent=[];frames=[];quiet=0;hits=0;start=time.monotonic()
    while not stop.is_set() and time.monotonic()-start<timeout:
        try:x=q.get(timeout=.1)
        except queue.Empty:continue
        active=float(np.std(x))>.008
        if not frames:
            recent.append(x);recent=recent[-12:];hits=hits+1 if active else 0
            if hits>=3:frames=recent[:]
        else:
            frames.append(x);quiet=0 if active else quiet+1
            if quiet>=23 or len(frames)>=350:break
    if stop.is_set() or not frames:return None,hz
    return np.concatenate(frames),hz
class Voice:
    """One half-duplex utterance; no disk recording. Stream closes before ASR/TTS."""
    def __init__(self):self.asr=ASR()
    def listen(self,device,stop,timeout=15):
        if stop.is_set():return None,16000
        q=queue.Queue(maxsize=100)
        if isinstance(device,tuple) and device[0]=='loopback':
            import pyaudiowpatch as pa
            p=pa.PyAudio()
            try:
                d=p.get_device_info_by_index(device[1])
                if not d.get('isLoopbackDevice'):raise ValueError('Not WASAPI loopback')
                hz=int(d['defaultSampleRate']); ch=min(2,int(d['maxInputChannels']))
                def cb(data,count,info,status):
                    if not stop.is_set():
                        try:q.put_nowait(np.frombuffer(data,dtype='<i2').astype(np.float32).reshape(-1,ch).mean(axis=1)/32768)
                        except queue.Full:pass
                    return (None,pa.paContinue)
                with p.open(format=pa.paInt16,channels=ch,rate=hz,input=True,input_device_index=device[1],frames_per_buffer=max(160,hz//50),stream_callback=cb) as stream:
                    return collect_frames(q,hz,stop,timeout)
            finally:p.terminate()
        hz=int(sd.query_devices(device,'input')['default_samplerate'])
        def cb(indata,*args):
            if not stop.is_set():
                try:q.put_nowait(indata[:,0].copy())
                except queue.Full:pass
        with sd.InputStream(device=device,channels=1,samplerate=hz,blocksize=max(160,hz//50),dtype='float32',callback=cb):
            return collect_frames(q,hz,stop,timeout)
    def play(self,wav,device,stop):
        with wave.open(io.BytesIO(wav),'rb') as w:
            hz=w.getframerate();channels=w.getnchannels();x=np.frombuffer(w.readframes(w.getnframes()),dtype='<i2').reshape(-1,channels)
        if stop.is_set():return
        # Keep output at device-supported rate; no change to global volume.
        info=sd.query_devices(device,'output');out_hz=int(info['default_samplerate'])
        if out_hz!=hz:
            n=int(len(x)*out_hz/hz);x=np.column_stack([np.interp(np.arange(n)*hz/out_hz,np.arange(len(x)),x[:,c]) for c in range(channels)]).astype(np.int16)
        if channels>int(info['max_output_channels']):x=x[:,0:1];channels=1
        with sd.OutputStream(device=device,samplerate=out_hz,channels=channels,dtype='int16') as stream:
            for i in range(0,len(x),max(160,out_hz//20)):
                if stop.is_set():break
                stream.write(x[i:i+max(160,out_hz//20)])
