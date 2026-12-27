from navigation import *
from runtime import launch_vision,stop_owned
import time,json
p=None
try:
    p=launch_vision()
    for kind in ('avatar_wall','cliff'):
        start=time.monotonic()
        try:
            v=inspect_image(Brain(),synthetic_avatar_png(kind))
            print(json.dumps({'synthetic':kind,'avatar':v.avatar_present,'valid_boxes':len(v.boxes),'floor':v.floor,'wall':v.wall,'drop':v.cliff,'caution':v.caution(),'metric_motion_allowed':v.core_obs().safe_forward,'seconds':round(time.monotonic()-start,2)},ensure_ascii=False),flush=True)
        except Exception as e:
            print(json.dumps({'synthetic':kind,'result':'unknown','error':type(e).__name__,'metric_motion_allowed':False,'seconds':round(time.monotonic()-start,2)}),flush=True)
finally:stop_owned(p)
