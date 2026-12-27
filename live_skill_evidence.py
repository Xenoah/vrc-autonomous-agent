"""Evidence-based non-LLM skill model from observed GUI transitions.
Separately grades real demonstrations and simulated policies. Never issues input."""
from collections import defaultdict
from pathlib import Path
import json
P=Path(__file__).parent
ALLOWED={
"gameplay":{"open_quick_menu":{"quick_menu"},"w_tap":{"translated"},"a_tap":{"translated"},"r_tap":{"action_menu"},"f4_tap":{"self_view_toggled"},"click_screen":{"camera_changed","unexpected_avatar"},"recover_robot_ctrl_backslash":{"robot_restored"},"recover_robot_shift_escape":set()},
"quick_menu":{"open_avatars":{"avatar_menu"}},
"avatar_menu":{"open_owned":{"owned_list"},"open_recent":{"recent_list"},"open_worlds":{"world_browser"},"explore_avatars":{"paid_shop"}},
"world_browser":{"open_current_world":{"world_details"},"search_exact":{"fuzzy_results","exact_result"}},
"world_details":{"new_instance":{"instance_dialog"},"select_you_are_here":{"invite_current"},"back_arrow":{"fuzzy_results"}},
"instance_dialog":{"select_invite":{"invite_selected"}},
"invite_selected":{"create_join":{"private_spawn"}},
"private_spawn":{"j_map":{"map2d"}},
"map2d":{"p_map":{"map3d"}},
"map3d":{"j_close":{"gameplay"}},
"fuzzy_results":{"choose_recent_verified":{"world_details"}},
"paid_shop":{"return_avatar_menu":{"avatar_menu"}}
}
# A verified observation can still be an undesirable transition.
CAUTION={"paid_shop","fuzzy_results","camera_changed","unexpected_avatar"}
def learn(events):
    table=defaultdict(lambda:{"verified":0,"unknown":0,"invalid":0,"caution":0,"outcomes":{}})
    ids=set()
    for e in events:
        if e["id"] in ids:raise ValueError("duplicate event")
        ids.add(e["id"])
        if e["source"]!="skydive_gui_human_label":raise ValueError("separate source required")
        state,action,nxt=e["state"],e["action"],e["next"]
        if action not in ALLOWED.get(state,{}):raise ValueError("action not allowlisted")
        a=table[(state,action)]
        if e["outcome"]=="unverified":
            a["unknown"]+=1;continue
        if e["outcome"]!="confirmed" or nxt not in ALLOWED[state][action]:
            a["invalid"]+=1;continue
        a["verified"]+=1
        if nxt in CAUTION:a["caution"]+=1
        a["outcomes"][nxt]=a["outcomes"].get(nxt,0)+1
    return [{"state":s,"action":a,**v,"total":v["verified"]+v["unknown"]+v["invalid"],"verified_posterior":round((1+v["verified"])/(2+v["verified"]+v["invalid"]+v["unknown"]),4),
             "proposal_only":True} for (s,a),v in sorted(table.items())]
def recommend(table,state,allowed_actions):
    """Rank only caller-approved actions with actual verified positive outcomes.
    Cautions, unverified and invalid moves do not become automatic actions."""
    eligible=[x for x in table if x["state"]==state and x["action"] in allowed_actions and x["verified"]>0 and not x["caution"] and not x["invalid"] and not x["unknown"]]
    return sorted(eligible,key=lambda x:(-x["verified_posterior"],-x["verified"],x["action"]))
if __name__=="__main__":
    e=json.loads((P/"results"/"real-transitions.json").read_text(encoding="utf-8-sig"))
    table=learn(e)
    result={"schema":1,"source":"manual confirmed screen transitions, not autonomous execution","events":len(e),"verified":sum(x["verified"] for x in table),"unknown":sum(x["unknown"] for x in table),"caution":sum(x["caution"] for x in table),"policy":table,"live_motion":False}
    (P/"results"/"real-observed-policy.json").write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf-8")
    print(json.dumps({k:v for k,v in result.items() if k!="policy"}))


