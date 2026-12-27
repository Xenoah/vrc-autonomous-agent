import tempfile,pathlib,tkinter as tk,socket,threading,json
from core import *
import panel
# GUI starts stopped. Create and test only this app, withdrawn and no input stream.
with tempfile.TemporaryDirectory() as td:
    panel.ROOT=pathlib.Path(td)
    root=tk.Tk();root.withdraw();p=panel.Panel(root);root.update()
    assert not p.session.active() and p.active.get().startswith('STOPPED')
    assert any(str(x).startswith('LB ') for x in p.indev['values'])
    p.private.set(True);p.arm();assert p.session.active();assert not p.auto.get()
    p.stop();assert not p.session.active();p.simulate()
    assert p.simlearn.counts('clear','explore','step_forward')[0]>0
    assert p.learner.counts('clear','explore','step_forward')==(0,0)
    p.close()
# Real socket serialization to ephemeral local test port, NOT VRChat.
rx=socket.socket(socket.AF_INET,socket.SOCK_DGRAM);rx.bind(('127.0.0.1',0));rx.settimeout(2);o=Osc(port=rx.getsockname()[1])
assert o.chat('mock test',10)
b,_=rx.recvfrom(1024);assert b.startswith(b'/chatbox/input') and b'[AI Muse]' in b
assert o.pulse('step_forward',threading.Event(),.01)
packets=[rx.recvfrom(1024)[0] for _ in range(7)]
assert all(p[-4:]==b'\\0\\0\\0\\0' for p in []) # actual float test below
import struct
assert struct.unpack('>f',packets[0][-4:])[0]==.25
assert all(struct.unpack('>f',p[-4:])[0]==0 for p in packets[1:])
o.close();rx.close()
l=Learner()
done,trace=run_sim(l);assert done
print(json.dumps({'gui':'started stopped; owner arm and stop verified; loopback listed; no capture','osc':'actual UDP localhost ephemeral test, no VRChat packets','simulation_steps':len(trace),'success':done,'learned_step':l.counts('clear','explore','step_forward'),'learned_ranking':l.ranking('clear','explore',ACTIONS)},ensure_ascii=False))
l.close()
