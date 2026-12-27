"""Alternating teacher/student imitation evidence. Never credits unobserved demonstrations."""
from pathlib import Path
import json
ROOT=Path(__file__).parent
def compare(teacher,student):
    if teacher.get("source")!="skydive_teacher" or student.get("source")!="tool_live":raise ValueError("source mismatch")
    if teacher.get("before")!=student.get("before"):return {"grade":"unverified","reason":"different start role"}
    if teacher.get("actual") in (None,"unknown") or student.get("grade")!="matched":return {"grade":"unverified","reason":"teacher or student result not established"}
    if teacher["actual"]!=student["actual"]:return {"grade":"mismatch","reason":"observed direction or state differs"}
    if teacher.get("pose_same") is not True or not teacher.get("metric_pose"):
        return {"grade":"direction_or_role_match","reason":"same semantic outcome; not identical trajectory or angle"}
    return {"grade":"matched","reason":"metric start and outcome verified"}
if __name__=="__main__":
    rows=[json.loads(x) for x in (ROOT/"training-runs/live-replay-evidence.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    current=next(x for x in rows[::-1] if x.get("action")=="continuous_scan_right" and x.get("record")=="observer_verdict")
    teacher={"source":"skydive_teacher","before":"gameplay","action":"mouse_right_click_at_screen_650_415","predicted":"look_right","actual":"look_right","pose_same":False,"metric_pose":False,"notes":"World landmarks moved left; also pitch changed. Student comparison is horizontal direction only."}
    failed={"source":"skydive_teacher","before":"gameplay","action":"Escape single tap","predicted":"quick_menu","actual":"unknown","notes":"Menu not visible after input; no positive teaching credit."}
    safe={k:v for k,v in current.items() if k!="id"}
    result={"teacher":teacher,"student":safe,"comparison":compare(teacher,current),"failed_teacher":failed}
    path=ROOT/"results/teacher-student-20261227.json";path.write_text(json.dumps(result,indent=2),encoding="utf-8")
    print(json.dumps(result["comparison"]))
