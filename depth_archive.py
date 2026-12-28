"""Bounded local depth-map checkpoint. No RGB or chat records."""
import json,os,zipfile
from pathlib import Path
from dataclasses import asdict
import numpy as np
from depth_atlas import View,MarkerAtlas
from stereo_depth import Calibration

def archive(path,cal,views,markers):
    if not cal.valid() or not 2<=len(views)<=6:raise ValueError("bad archive calibration or count")
    epoch=views[0].epoch
    for v in views:
        v.validate(cal)
        if v.epoch!=epoch:raise ValueError("mixed epoch")
    if markers.epoch!=epoch or len({v.stamp for v in views})!=len(views):raise ValueError("invalid atlas session")
    meta={"version":1,"calibration":asdict(cal),"epoch":epoch,
        "views":[{"rotation":v.rotation.tolist(),"translation":v.translation.tolist(),"stamp":v.stamp} for v in views],
        "markers":markers.checkpoint()}
    dest=Path(path);tmp=dest.with_name(dest.name+".tmp")
    with tmp.open("wb") as file:
        np.savez_compressed(file,depth=np.stack([v.depth.astype(np.float32) for v in views]),meta=json.dumps(meta,allow_nan=False))
    os.replace(tmp,dest)

def restore(path,epoch):
    p=Path(path)
    if p.stat().st_size>40_000_000:raise ValueError("oversize checkpoint")
    with zipfile.ZipFile(p) as z:
        info=z.infolist()
        if len(info)!=2 or {i.filename for i in info}!={"depth.npy","meta.npy"} or sum(i.file_size for i in info)>48_000_000:raise ValueError("invalid checkpoint container")
    with np.load(p,allow_pickle=False) as z:
        meta=json.loads(str(z["meta"]));depth=z["depth"]
    if meta.get("version")!=1 or meta.get("epoch")!=epoch:raise ValueError("different atlas session")
    c=Calibration(**meta["calibration"]);rows=meta["views"]
    if not c.valid() or not 2<=len(rows)<=6 or depth.shape!=(len(rows),c.height,c.width):raise ValueError("invalid checkpoint shape")
    views=[View(d,np.asarray(r["rotation"]),np.asarray(r["translation"]),r["stamp"],epoch,True) for r,d in zip(rows,depth)]
    for v in views:v.validate(c)
    if len({v.stamp for v in views})!=len(views):raise ValueError("duplicate views")
    return c,views,MarkerAtlas.restore(meta["markers"],epoch)

