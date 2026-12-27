"""Read-only VRChat connection lifecycle from its ordinary local output log.
Only categorical events and hashed epoch; no log text, identities or world IDs.
"""
from pathlib import Path
import hashlib,re
LOG=Path.home()/"AppData/LocalLow/VRChat/VRChat"
def parse(data,identity="",base=0):
    state="UNKNOWN";epoch=None;offset=base;loaded=False
    for line in data.splitlines(keepends=True):
        s=line.lower()
        if b"[behaviour]" in s:
            if b"onleftroom" in s or b"disconnected" in s:
                state="DISCONNECTED";epoch=None;loaded=False
            elif b"entering room" in s or b"joining" in s or b"connecting" in s:
                state="TRANSITION";epoch=None;loaded=False
            elif b"entering world" in s and loaded:
                state="IN_WORLD";epoch=hashlib.sha256(f"{identity}:{offset}".encode()).hexdigest()[:24]
        if b"world loaded" in s:loaded=True
        offset+=len(line)
    return {"state":state,"epoch":epoch}
def current(root=LOG):
    try:
        p=max(root.glob("output_log_*.txt"),key=lambda p:p.stat().st_mtime)
        size=p.stat().st_size;start=max(0,size-2_000_000)
        with p.open("rb") as f:f.seek(start);data=f.read(2_000_000)
        return parse(data,p.name,start)
    except (OSError,ValueError):return {"state":"UNKNOWN","epoch":None}
if __name__=="__main__":
    import json
    d=current();print(json.dumps({"state":d["state"],"epoch_valid":bool(d["epoch"])}))
