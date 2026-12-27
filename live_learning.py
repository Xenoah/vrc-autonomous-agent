"""Evidence reward and bounded curriculum promotion. No game input.
Teacher-only and unverified cases never earn positive reward. Visual movement
is not metric navigation readiness, regardless of its score.
"""
from collections import defaultdict
from pathlib import Path
import json
ROOT=Path(__file__).resolve().parent
def aggregate(records):
    latest={}
    for row in records:
        if row.get("source")=="tool_live" and row.get("input_sent") and row.get("id"):latest[row["id"]]=row
    skills=defaultdict(list)
    for row in latest.values():skills[row["action"]].append(row)
    result={}
    for action,history in sorted(skills.items()):
        valid=[r for r in history if r.get("grade")=="matched" and r.get("capture_before_after")]
        uncertain=sum(r.get("grade")!="matched" for r in history)
        recent=history[-3:]
        promotable=len(valid)>=3 and len(recent)==3 and all(r.get("grade")=="matched" and r.get("capture_before_after") for r in recent)
        metric=all(r.get("metric_position",False) for r in valid) if valid else False
        safe_rehearsal=action=="osc_quick_menu_toggle" or action.startswith(("osc_look_","continuous_scan_","map_look_"))
        result[action]={"attempts":len(history),"visual_verified":len(valid),"uncertain":uncertain,"reward":len(valid)-uncertain,"recent_three_verified":promotable,"private_rehearsal_eligible":promotable and safe_rehearsal,"metric_navigation_eligible":False,"metric_evidence":metric}
    return result
if __name__=="__main__":
    data=[json.loads(x) for x in (ROOT/"training-runs/live-replay-evidence.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    policy=aggregate(data)
    (ROOT/"results/visual-learned-skills.json").write_text(json.dumps(policy,indent=2),encoding="utf-8")
    print(json.dumps(policy))
