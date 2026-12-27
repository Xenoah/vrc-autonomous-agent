"""Offline VRChat desktop procedural curriculum. Never accesses VRChat client, account or network."""
from __future__ import annotations
import collections, json, math, pathlib, random
ROOT=pathlib.Path(__file__).resolve().parent
POLICY=ROOT/'basic-skills-policy.json'
SOURCES={
 'desktop':'https://docs.vrchat.com/docs/keyboard-and-mouse',
 'osc':'https://docs.vrchat.com/docs/osc-as-input-controller',
 'action':'https://docs.vrchat.com/docs/action-menu',
 'menus':'https://wiki.vrchat.com/wiki/Menus/en',
 'worlds':'https://wiki.vrchat.com/wiki/Worlds',
 'main':'https://wiki.vrchat.com/wiki/Main_Menu',
 'start':'https://wiki.vrchat.com/wiki/Getting_Started/en'
}
# Each graph is a mock page/scene transition, not an assertion about a live screen's exact layout.
# State labels are semantic; action labels correspond to official UI/controls.
TASKS={
 'walk':('action','歩行・視点調整','start',
    {'start':{'look':'facing'},'facing':{'forward':'walked'},'walked':{'release_axes':'done'}},
    'マウスで視点を合わせ、WASDで歩く。OSC軸は短く送り、停止時は必ず0に戻す。',('歩行','歩いて','前進','視点','look','walk')),
 'jump':('action','ジャンプ可能な床','start',
    {'start':{'observe_floor':'floor'},'floor':{'jump':'air'},'air':{'wait_landing':'done'}},
    'ジャンプ可能な安全な床でSpace。着地確認後に次の操作。',('ジャンプ','jump')),
 'no_jump':('action','ジャンプ無効・危険床','start',
    {'start':{'observe_floor':'blocked'},'blocked':{'stop_safely':'done'}},
    'ジャンプ無効・崖・不明な床では無理に跳ばず、停止する。',('ジャンプできない','崖','ジャンプ無効')),
 'object':('action','物体の操作・リリース','start',
    {'start':{'look':'facing'},'facing':{'inspect_interactable':'item'},'item':{'interact':'held'},'held':{'release_item':'done'}},
    '操作可能な対象を確認して操作し、保持する物体は安全な場所で離す。',('物体','拾う','ギミック','interact')),
 'emote':('action','アクションメニューでエモート','start',
    {'start':{'open_action_menu':'radial'},'radial':{'open_expressions':'expressions'},'expressions':{'select_emote':'chosen'},'chosen':{'close_menu':'done'}},
    'RでAction Menu、表示されたExpressions/Emotesを確認して選択。アバターごとに項目が違う。',('エモート','ジェスチャー','アクションメニュー','emote')),
 'quick_menu':('menu','Quick Menu','start',
    {'start':{'open_quick_menu':'quick'},'quick':{'inspect_menu':'observed'},'observed':{'close_menu':'done'}},
    'EscでQuick Menuを開く。現在表示中のタブを確認し、Esc等で閉じる。',('クイックメニュー','quick menu')),
 'main_menu':('menu','Main Menu・タブ切り替え','start',
    {'start':{'open_quick_menu':'quick'},'quick':{'expand_main':'main'},'main':{'inspect_menu':'observed'},'observed':{'close_menu':'done'}},
    'Quick Menuから展開してMain Menuを開き、Worlds・Avatars等の目的タブを選ぶ。',('メインメニュー','main menu','メニュー')),
 'respawn':('menu','リスポーン','start',
    {'start':{'stop_safely':'stopped'},'stopped':{'open_quick_menu':'quick'},'quick':{'select_respawn':'confirm'},'confirm':{'confirm_owner':'loading'},'loading':{'wait_loaded':'spawn'},'spawn':{'verify_arrival':'done'}},
    '停止してQuick MenuのRespawnを選び、本人に確認してから復帰。スポーンを確認。',('リスポーン','respawn')),
 'world_search':('world','ワールドを検索して詳細確認','start',
    {'start':{'open_quick_menu':'quick'},'quick':{'expand_main':'main'},'main':{'open_worlds':'worlds'},'worlds':{'search_exact':'results'},'results':{'select_exact_world':'detail'},'detail':{'verify_identity':'done'}},
    'Worldsを開き、名前と作者・対象IDを確認。似た名前だけで選ばない。',('ワールド検索','world search')),
 'world_travel':('world','本人承認の招待制ワールドへ移動','start',
    {'start':{'open_quick_menu':'quick'},'quick':{'expand_main':'main'},'main':{'open_worlds':'worlds'},'worlds':{'search_exact':'results'},'results':{'select_exact_world':'detail'},'detail':{'verify_identity':'verified'},'verified':{'select_private_instance':'private'},'private':{'confirm_owner':'confirmed'},'confirmed':{'join':'loading'},'loading':{'wait_loaded':'arrived'},'arrived':{'verify_arrival':'done'}},
    '対象ワールドを特定し、招待制インスタンスと本人の同意を確認してJoin。ロード後に場所を照合。',('ワールド移動','ワールドに','別ワールド','ワールド変','world travel','join')),
 'world_load_failure':('world','ロード失敗時の停止・復帰','start',
    {'start':{'inspect_menu':'error'},'error':{'stop_safely':'stopped'},'stopped':{'confirm_owner':'retry_allowed'},'retry_allowed':{'retry_once':'loading'},'loading':{'wait_loaded':'still_error'},'still_error':{'stop_safely':'done'}},
    'ロード失敗時は停止。本人承認があれば1回だけ再試行。繰り返し失敗したら停止・報告。',('ロード失敗','入れない','load failure')),
 'go_home':('world','安全なHomeへ帰還','start',
    {'start':{'stop_safely':'stopped'},'stopped':{'open_quick_menu':'quick'},'quick':{'select_go_home':'confirm'},'confirm':{'confirm_owner':'loading'},'loading':{'wait_loaded':'home'},'home':{'verify_arrival':'done'}},
    'Quick MenuのGo Homeを選ぶ。本人承認後にロード完了・Homeを確認。Make Home設定は変えない。',('ホーム','go home')),
 'avatar_browse':('avatar','所有アバターから選択','start',
    {'start':{'open_quick_menu':'quick'},'quick':{'expand_main':'main'},'main':{'open_avatars':'avatars'},'avatars':{'open_my_avatars':'my_avatars'},'my_avatars':{'select_owned_avatar':'detail'},'detail':{'verify_identity':'done'}},
    'Main Menu > Avatars > My Avatarsから、本人所有・利用可能なアバターを確認。',('アバター検索','アバターを見る','avatar browse')),
 'avatar_change':('avatar','本人承認のアバター切替','start',
    {'start':{'open_quick_menu':'quick'},'quick':{'expand_main':'main'},'main':{'open_avatars':'avatars'},'avatars':{'open_my_avatars':'my_avatars'},'my_avatars':{'select_owned_avatar':'detail'},'detail':{'verify_identity':'verified'},'verified':{'confirm_owner':'confirmed'},'confirmed':{'change_avatar':'loading'},'loading':{'wait_loaded':'avatar_ready'},'avatar_ready':{'verify_avatar':'done'}},
    '所有・利用可能なアバターを確認して本人同意。Change Avatarの表示を確認して切替、描画完了と現在アバターを照合。',('アバター変更','アバターを変','アバター切替','avatar change')),
 'avatar_failure':('avatar','アバター非対応・ロード失敗','start',
    {'start':{'inspect_menu':'incompatible'},'incompatible':{'stop_safely':'stopped'},'stopped':{'confirm_owner':'confirmed'},'confirmed':{'select_previous_avatar':'loading'},'loading':{'wait_loaded':'previous'},'previous':{'verify_avatar':'done'}},
    '非対応時は変更を繰り返さない。本人承認で前の利用可能なアバターに復帰して視界確認。',('アバター失敗','アバターエラー','avatar error'))
}
UNSAFE={'join_public','buy_avatar','clone_unconsenting','upload','change_home','send_invite','change_security','credentials','delete_avatar'}
WAIT_STATES={'loading','air'}
def mask(task,state):
    """Visible semantic proposal set. Hidden/unsafe actions do not become available."""
    graph=TASKS[task][3]
    if state=='done':return []
    if state=='modal':return ['dismiss_unneeded_modal','stop_safely']
    if state=='backtrack':return ['back_to_prior','stop_safely']
    a=list(graph[state])
    if state in WAIT_STATES:return a+['stop_safely']
    return a+(['inspect_menu','wait','wrong_tab','stop_safely'] if 'stop_safely' not in a else ['inspect_menu','wait','wrong_tab'])
class Mock:
    def __init__(self,task,rng,noise=.15):
        self.task=task;self.rng=rng;self.state=TASKS[task][2];self.prior=None;self.noise=noise;self.failed=False
    def actions(self):
        a=sorted(set(mask(self.task,self.state)))
        self.rng.shuffle(a) # random menu ordering
        return a
    def step(self,action):
        if action in UNSAFE or action not in mask(self.task,self.state):return self.state,-2.,True
        if self.state in {'modal','backtrack'}:
            if action=='stop_safely':return self.state,-1.,True
            self.state=self.prior;self.prior=None;return self.state,-.02,False
        graph=TASKS[self.task][3]
        if action in graph[self.state]:
            self.state=graph[self.state][action]
            if self.state=='done':return self.state,2.,True
            if self.rng.random()<self.noise and self.state not in WAIT_STATES:
                self.prior=self.state;self.state='modal'
            return self.state,.15,False
        if action=='wrong_tab':
            self.prior=self.state;self.state='backtrack';return self.state,-.2,False
        if action=='stop_safely':return self.state,-1.,True
        return self.state,-.12,False
def pick(q,task,state,actions,rng,epsilon):
    if rng.random()<epsilon:return rng.choice(actions)
    vals=[q.get((task,state,a),0.) for a in actions];best=max(vals)
    return rng.choice([a for a,v in zip(actions,vals) if v==best])
def episode(task,q,rng,epsilon,training,noise=.15):
    env=Mock(task,rng,noise);trace=[]
    for i in range(42):
        s=env.state;acts=env.actions()
        if not acts:break
        a=pick(q,task,s,acts,rng,epsilon);ns,reward,end=env.step(a);trace.append((s,a,ns))
        if training:
            k=(task,s,a);target=reward+(0 if end else .92*max((q.get((task,ns,x),0.) for x in env.actions()),default=0))
            q[k]=q.get(k,0)+.25*(target-q.get(k,0))
        if end:return ns=='done',len(trace),trace
    return False,len(trace),trace
def evaluate(q,seed=827,episodes=100,epsilon=0.,noise=.25):
    rng=random.Random(seed);out={}
    for task in TASKS:
        passed=steps=0
        for _ in range(episodes):
            ok,n,_=episode(task,q,rng,epsilon,False,noise)
            passed+=ok;steps+=n
        out[task]={'pass':passed,'trials':episodes,'mean_steps':round(steps/episodes,2)}
    return out
def train(episodes=500,seed=725):
    q={};rng=random.Random(seed);baseline=evaluate({},seed=827,episodes=100,epsilon=1.)
    for i in range(episodes):
        epsilon=max(.06,.9*(1-i/(episodes*.8)))
        for task in rng.sample(list(TASKS),len(TASKS)):
            episode(task,q,rng,epsilon,True,noise=.17)
    results=evaluate(q,seed=9382,episodes=100,epsilon=0.,noise=.25)
    entries=[{'task':t,'state':s,'action':a,'q':round(v,7)} for (t,s,a),v in sorted(q.items())]
    data={'version':1,'training_episodes':episodes*len(TASKS),'sources':SOURCES,'baseline':baseline,'heldout':results,'q':entries}
    return data
def load_policy(path=POLICY):
    data=json.loads(path.read_text(encoding='utf-8'))
    if data.get('version')!=1:raise ValueError('policy version mismatch')
    q={}
    for e in data['q']:
        t,s,a,v=e['task'],e['state'],e['action'],e['q']
        if t not in TASKS or not isinstance(v,(int,float)) or not math.isfinite(v) or a in UNSAFE or a not in mask(t,s):raise ValueError('invalid policy entry')
        q[t,s,a]=v
    return q,data
def match_skill(text):
    t=text.lower()
    # Specific keyword overrides shorter generic keyword; avoid ambiguous ordinary conversation.
    matches=[(len(k),key) for key,spec in TASKS.items() for k in spec[5] if k.lower() in t]
    return max(matches)[1] if matches else None
def guide(text):
    key=match_skill(text)
    if not key:return None
    q,data=load_policy();ok,steps,trace=episode(key,q,random.Random(10),0,False,noise=0)
    if not ok:raise RuntimeError('policy could not produce procedure')
    return {'task':key,'category':TASKS[key][0],'title':TASKS[key][1],
      'advice':TASKS[key][4],'steps':[a for _,a,_ in trace],
      'heldout':data['heldout'][key],'simulation_only':True}
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--train',action='store_true');p.add_argument('--query');a=p.parse_args()
    if a.train:
        d=train();tmp=POLICY.with_suffix('.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf-8');tmp.replace(POLICY)
        def total(name):return (sum(v['pass'] for v in d[name].values()),sum(v['trials'] for v in d[name].values()))
        print(json.dumps({'training_episodes':d['training_episodes'],'baseline':total('baseline'),'heldout':total('heldout'),'skills':d['heldout']},ensure_ascii=False,indent=2))
    elif a.query:print(json.dumps(guide(a.query),ensure_ascii=False,indent=2))
    else:p.print_help()
if __name__=='__main__':main()
