"""Read-only overlay runtime, explicit human handoff; manages only its own VLM.
No game input, public operation, automatic startup, or microphone activation.
"""
import argparse,subprocess,sys,time,threading
from pathlib import Path
from agent_supervisor import memory_mib,STOP,Lease
from runtime import ready,launch_vision,stop_owned
ROOT=Path(__file__).resolve().parent
def run(seconds,semantic,launch,admitted,atlas_world=None,fast=False):
    if not admitted:raise RuntimeError("fresh private owner handoff required")
    if not 1<=seconds<=300:raise ValueError("bounded overlay duration")
    if STOP.exists() or (ROOT/"training-runs/overlay-stop.flag").exists():raise RuntimeError("stop latch set")
    owned=None;observer=None;cancel=threading.Event()
    with Lease(ROOT/"training-runs/observer-operator.lock"):
        try:
            if semantic and not ready(23866):
                if not launch:print("VLM offline: geometry-only observation",flush=True);semantic=False
                else:
                    ram=memory_mib()
                    if ram is None or ram<3584:raise RuntimeError("insufficient memory to start VLM")
                    owned=launch_vision(cancel)
            cmd=[sys.executable,"-B",str(ROOT/"overlay_monitor.py"),"--overlay","--seconds",str(seconds)]
            if semantic:cmd.append("--semantic")
            if fast:cmd.append("--fast-detector")
            if atlas_world:cmd.extend(["--atlas-world",atlas_world])
            observer=subprocess.Popen(cmd,cwd=ROOT)
            deadline=time.monotonic()+seconds+8
            while observer.poll() is None and time.monotonic()<deadline:
                ram=memory_mib()
                if STOP.exists() or ram is not None and ram<1536:
                    print("Observer stopped by safety latch or memory guard",flush=True);break
                time.sleep(.25)
            if observer.poll() is None:stop_owned(observer)
            return observer.returncode
        finally:
            cancel.set()
            stop_owned(observer);stop_owned(owned)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seconds",type=int,default=30);p.add_argument("--semantic",action="store_true");p.add_argument("--start-local-vision",action="store_true");p.add_argument("--atlas-world");p.add_argument("--fast-detector",action="store_true")
    for f in ("muse-released","private-solo","owner-present"):p.add_argument("--"+f,action="store_true")
    a=p.parse_args();raise SystemExit(run(a.seconds,a.semantic,a.start_local_vision,a.muse_released and a.private_solo and a.owner_present,a.atlas_world,a.fast_detector))
