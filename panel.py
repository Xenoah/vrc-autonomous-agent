import tkinter as tk
from tkinter import ttk,filedialog,messagebox
import pathlib, threading, queue, time, json
from core import *
ROOT=pathlib.Path(__file__).resolve().parent
class Panel:
    def __init__(self,root):
        self.root=root;root.title('Muse / VRChat Private Companion');root.geometry('940x770')
        self.brain=Brain();self.session=Session();self.learner=Learner(ROOT/'owner-experience.sqlite');self.simlearn=Learner(ROOT/'simulation-experience.sqlite');self.guard=Guard(self.learner);self.osc=None;self.owned_muse=None
        self.obs=Observation();self.voice=None;self.busy=False;self.pending=None;self.last_feedback=None;self.events=queue.Queue()
        self.active=tk.StringVar(value='STOPPED / マイクOFF');self.phase=tk.StringVar(value='待機');self.status=tk.StringVar(value='Local services: unknown')
        self.private=tk.BooleanVar();self.speech=tk.BooleanVar();self.chatbox=tk.BooleanVar();self.auto=tk.BooleanVar();self.lang=tk.StringVar(value='ja')
        frm=ttk.Frame(root,padding=12);frm.pack(fill='both',expand=True)
        ttk.Label(frm,text='MUSE / OWNER-ONLY COMPANION',font=('Consolas',20,'bold')).pack(anchor='w')
        ttk.Label(frm,textvariable=self.active,font=('Meiryo',14,'bold')).pack(anchor='w',pady=4)
        ttk.Label(frm,textvariable=self.phase).pack(anchor='w');ttk.Label(frm,textvariable=self.status).pack(anchor='w')
        ttk.Checkbutton(frm,text='招待制のプライベート空間で、会話相手は本人のみ（他者参加時は停止）',variable=self.private).pack(anchor='w')
        row=ttk.Frame(frm);row.pack(fill='x',pady=4)
        ttk.Button(row,text='会話開始（文字入力のみ）',command=self.arm).pack(side='left')
        ttk.Button(row,text='緊急停止 / STOP',command=self.stop).pack(side='left',padx=8)
        ttk.Button(row,text='サービス確認',command=self.check_health).pack(side='left')
        ttk.Label(row,text='15分で自動停止').pack(side='left',padx=8)
        box=ttk.LabelFrame(frm,text='選択した音声デバイスだけを使用（初期OFF）');box.pack(fill='x',pady=4)
        self.invar=tk.StringVar();self.outvar=tk.StringVar();self.indev=ttk.Combobox(box,textvariable=self.invar,state='readonly',width=76);self.outdev=ttk.Combobox(box,textvariable=self.outvar,state='readonly',width=76)
        ttk.Label(box,text='入力').grid(row=0,column=0);self.indev.grid(row=0,column=1,sticky='ew')
        ttk.Label(box,text='出力').grid(row=1,column=0);self.outdev.grid(row=1,column=1,sticky='ew')
        r=ttk.Frame(box);r.grid(row=2,column=1,sticky='w')
        ttk.Button(r,text='更新',command=self.devices).pack(side='left');ttk.Combobox(r,textvariable=self.lang,values=('ja','en','auto'),state='readonly',width=5).pack(side='left',padx=4)
        ttk.Checkbutton(r,text='音声返信',variable=self.speech).pack(side='left')
        ttk.Checkbutton(r,text='連続会話',variable=self.auto).pack(side='left')
        ttk.Checkbutton(r,text='OSCチャットボックスへ送る',variable=self.chatbox).pack(side='left')
        ttk.Button(r,text='聞き取り開始',command=self.listen).pack(side='left',padx=4)
        box.columnconfigure(1,weight=1)
        row=ttk.Frame(frm);row.pack(fill='x',pady=6)
        self.text=ttk.Entry(row);self.text.pack(side='left',fill='x',expand=True);self.text.bind('<Return>',lambda _:self.submit())
        ttk.Button(row,text='Museへ',command=self.submit).pack(side='left')
        row=ttk.Frame(frm);row.pack(fill='x')
        ttk.Button(row,text='手動フレームを解析',command=self.choose_frame).pack(side='left')
        ttk.Button(row,text='模擬自律行動＆学習',command=self.simulate).pack(side='left',padx=6)
        ttk.Button(row,text='基本操作学習',command=self.show_basics).pack(side='left')
        ttk.Button(row,text='回避デモ',command=self.nav_demo).pack(side='left')
        ttk.Button(row,text='判断○',command=lambda:self.feedback(True)).pack(side='left')
        ttk.Button(row,text='判断×',command=lambda:self.feedback(False)).pack(side='left')
        ttk.Button(row,text='学習状況',command=self.show_learning).pack(side='left')
        ttk.Button(row,text='学習初期化',command=self.clear_learning).pack(side='left')
        ttk.Label(frm,text='実機移動は安全な継続観察が未接続のため提案のみ。OSCは明示選択した会話のみ。').pack(anchor='w')
        self.log=tk.Text(frm,height=16,wrap='word',state='disabled');self.log.pack(fill='both',expand=True,pady=6)
        self.private.trace_add('write',lambda *_:self.stop() if not self.private.get() and self.session.active() else None)
        root.protocol('WM_DELETE_WINDOW',self.close);root.after(100,self.poll);self.devices();self.check_health()
    def post(self,s):self.events.put(('log',s))
    def onlog(self,s):
        self.log.configure(state='normal');self.log.insert('end',s+'\n');self.log.see('end');self.log.configure(state='disabled')
    def poll(self):
        while True:
            try:kind,value=self.events.get_nowait()
            except queue.Empty:break
            if kind=='log':self.onlog(value)
            elif kind=='phase':self.phase.set(value)
            elif kind=='health':self.status.set(value)
            elif kind=='end':self.busy=False
            elif kind=='reply':self.onlog(value)
            elif kind=='continue':
                self.busy=False
                if self.auto.get() and self.session.active():self.root.after(850,self.listen)
        if not self.session.active() and self.active.get().startswith('ARMED'):
            self.active.set('STOPPED / マイクOFF');self.auto.set(False);self.phase.set('停止')
            if self.owned_muse is not None:
                from runtime import stop_owned
                stop_owned(self.owned_muse);self.owned_muse=None
        self.root.after(100,self.poll)
    def devices(self):
        try:
            import sounddevice as sd
            d=sd.query_devices()
            from audio import loopback_devices
            self.indev['values']=[f"{i}: {v['name']}" for i,v in enumerate(d) if v['max_input_channels']>0]+[f'LB {i}: {name}' for i,name in loopback_devices()]
            self.outdev['values']=[f"{i}: {v['name']}" for i,v in enumerate(d) if v['max_output_channels']>0]
        except Exception as e:self.onlog(f'Audio device error: {type(e).__name__}')
    def arm(self):
        if self.busy:return
        if not self.private.get():messagebox.showinfo('確認','本人のみのプライベート環境を確認してください');return
        self.session.arm(True);self.brain.history.clear();self.obs=Observation();self.last_feedback=None
        self.active.set('ARMED / AI Muse / マイクOFF');self.onlog('Muse AIです。音声の聞き取りはボタンで開始します。LB入力は選択した出力の全音声を拾います。VRChatのみをその出力に流すこと。')
    def stop(self):
        self.session.stop();self.auto.set(False);self.obs=Observation();self.pending=None;self.last_feedback=None;self.brain.history.clear();self.active.set('STOPPED / マイクOFF');self.phase.set('停止')
        if self.owned_muse is not None:
            from runtime import stop_owned
            stop_owned(self.owned_muse);self.owned_muse=None
        self.log.configure(state='normal');self.log.delete('1.0','end');self.log.configure(state='disabled')
    def close(self):
        self.stop()
        if self.osc:self.osc.close()
        self.learner.close();self.simlearn.close()
        self.root.destroy()
    def check_health(self):
        def work():self.events.put(('health',' / '.join(f'{k}: {v}' for k,v in health().items())))
        threading.Thread(target=work,daemon=True).start()
    def selectaudio(self,need_in=False):
        raw=self.invar.get().split(':',1)[0] if need_in else ''
        i=('loopback',int(raw[3:])) if raw.startswith('LB ') else int(raw) if raw else None
        o=int(self.outvar.get().split(':',1)[0]) if self.speech.get() else None
        if need_in and isinstance(i,tuple) and o is not None:raise ValueError('Loopback入力時は音声返信をOFFにしてOSCチャットを選択')
        if need_in and o is not None and i==o:raise ValueError('入力と出力が同じです')
        return i,o
    def submit(self):
        text=self.text.get().strip();self.text.delete(0,'end')
        if goal_type(text)=='stop':self.stop();return
        if not self.session.active() or self.busy:return
        try:_,out=self.selectaudio()
        except Exception:self.onlog('音声出力を選択してください');return
        self.start_worker(text,None,out)
    def listen(self):
        if not self.session.active() or self.busy:return
        try:
            i,o=self.selectaudio(True)
            if i is None:raise ValueError('入力デバイスを選択してください')
        except Exception as e:self.onlog(str(e));return
        self.start_worker(None,i,o)
    def start_worker(self,text,i,o):
        self.busy=True;self.last_feedback=None;epoch=self.session.epoch;stop=self.session.event;chat=self.chatbox.get();lang=self.lang.get();is_voice=text is None
        def work():
            try:
                if text is None:
                    self.events.put(('phase','聞き取り中'))
                    if self.voice is None:
                        from audio import Voice
                        self.voice=Voice()
                    x,hz=self.voice.listen(i,stop)
                    if x is None or not self.session.active(epoch):return
                    self.events.put(('phase','文字起こし'))
                    heard=self.voice.asr.transcribe(x,hz,lang)
                    del x
                    from semantic_perception import voice_intent
                    observation=voice_intent(heard)
                    self.post("ASR cue: "+observation["intent"]+" (observation only)")
                    if observation["intent"]=="stop":self.session.stop();return
                else:heard=text
                if not self.session.active(epoch) or not self.session.accept(heard):return
                if goal_type(heard)=='stop':self.events.put(('phase','音声停止'));self.session.stop();return
                self.post('YOU: '+clean(heard,120))
                goal=goal_type(heard);obs=self.obs;allowed=self.guard.allowed(obs,goal,self.session.active(epoch))
                self.events.put(('phase','観察 → 計画 / Muse'))
                from basic_training import guide
                learned=guide(heard)
                if learned is not None:
                    self.post('操作学習済みの提案（模擬）: '+learned['title'])
                    self.post(' → '.join(learned['steps']))
                    p=Plan('reply',learned['advice'][:100],'offline learned procedure; no execution')
                else:
                    from runtime import launch_muse,stop_owned
                    if not self.session.active(epoch):return
                    if not __import__('runtime').ready(23865):
                        self.events.put(('phase','Museロード / 空きメモリ監視'))
                        owned=launch_muse(cancel=stop)
                        if not self.session.active(epoch):stop_owned(owned);return
                        self.owned_muse=owned
                        # Lifetime memory watchdog only for this companion-owned process.
                        if owned:
                            def watchdog():
                                from runtime import metrics,memory,stop_owned
                                m=metrics();sampler=m.Sampler()
                                try:
                                    while not stop.wait(1):
                                        if not self.session.active(epoch):break
                                        try:ram,cap,gpu=memory(sampler,m)
                                        except Exception:continue
                                        if ram<1.5 or gpu<.25:
                                            self.post('メモリ余裕不足。Museを停止しました。');self.session.stop();break
                                finally:sampler.close();stop_owned(owned)
                            threading.Thread(target=watchdog,daemon=True).start()
                    p=self.brain.plan(heard,obs,goal,allowed,self.learner.ranking(obs.scene,goal,allowed))
                if not self.session.active(epoch):return
                p=self.guard.validate(p,obs,goal,self.session.active(epoch))
                self.events.put(('phase','行動選択 → 確認'));self.post('PLAN: '+p.action+' / '+p.rationale)
                self.last_feedback=(obs.scene,goal,p.action) if (p.action=='reply' and p.reply) or p.action in MOVES else None
                if p.action in MOVES:
                    self.post('実機移動は提案のみ：'+p.action+'。継続観察未接続。');self.obs=Observation()
                if p.action=='stop':self.session.stop();return
                if p.reply:
                    self.session.remember_reply(p.reply);self.post('AI Muse: '+p.reply)
                    if chat and self.session.active(epoch):
                        if self.osc is None:self.osc=Osc()
                        self.osc.chat(p.reply)
                    if o is not None and self.session.active(epoch):
                        self.events.put(('phase','音声合成 → 発話'))
                        wav=self.brain.tts(p.reply)
                        if not self.session.active(epoch):return
                        if self.voice is None:
                            from audio import Voice
                            self.voice=Voice()
                        self.voice.play(wav,o,stop)
                        del wav
                self.events.put(('phase','確認・待機'))
            except Exception as e:
                self.last_feedback=None;self.post('処理停止: '+type(e).__name__+' '+clean(str(e),120))
                self.session.stop() # no repeated failure/echo loop
            finally:self.events.put(('continue' if is_voice else 'end',None))
        threading.Thread(target=work,daemon=False).start()
    def choose_frame(self):
        if not self.session.active() or self.busy:return
        p=filedialog.askopenfilename(filetypes=[('Image','*.png *.jpg *.jpeg')])
        if not p:return
        if pathlib.Path(p).stat().st_size>4000000:self.onlog('画像が大きすぎます');return
        self.busy=True;epoch=self.session.epoch
        def work():
            try:
                from runtime import launch_vision,stop_owned
                owned=launch_vision(cancel=self.session.event)
                try:
                    if not self.session.active(epoch):return
                    from navigation import inspect_image
                    visual=inspect_image(self.brain,pathlib.Path(p).read_bytes())
                    o=visual.core_obs()
                    self.post('VLM: avatar='+visual.avatar_present+' boxes='+str(len(visual.boxes))+' floor='+visual.floor+' wall='+visual.wall+' drop='+visual.cliff+' / '+visual.caution())
                finally:stop_owned(owned)
                if self.session.active(epoch):
                    self.obs=o;self.post('OBS: '+o.scene+' / '+o.summary+' / confidence='+str(o.confidence));self.post('手動フレームは参考情報のみ。実機移動はしません。')
            except Exception as e:self.post('VLM unavailable: '+type(e).__name__)
            finally:self.events.put(('end',None))
        threading.Thread(target=work,daemon=True).start()
    def simulate(self):
        if self.busy:return
        done,t=run_sim(self.simlearn);self.onlog('SIM '+str(len(t))+' steps / goal='+str(done))
        for x in t:self.onlog(str(x))
        self.onlog('模擬学習記録は実機の本人フィードバックと分離。')
    def nav_demo(self):
        from navigation import example,decide,run_reactive_demo
        import time
        g,s,t,av=example();p=g.plan(s,t,av)
        d=decide(g,s,t,av,time.monotonic(),verified_geometry=True,armed=True)
        self.onlog('回避デモ: '+str(d)+' / '+str((len(p)-1)*g.cell)+'m')
        done,trace,reason=run_reactive_demo();self.onlog(f'閉ループ再計画: {len(trace)} steps / goal={done} / {reason}')
        self.onlog('模擬地形のみ。RGBフレーム単独から距離・足場・進行可否を断定しない。')
    def show_basics(self):
        from basic_training import load_policy,TASKS
        q,d=load_policy()
        self.onlog('基本操作学習: '+str(d['training_episodes'])+' 模擬エピソード')
        for task,rec in d['heldout'].items():self.onlog(TASKS[task][1]+': '+str(rec['pass'])+'/'+str(rec['trials']))
        self.onlog('本番操作は未検証。学習済みの操作手順は会話で提案する。')
    def feedback(self,success):
        if not self.last_feedback:return
        self.learner.record(*self.last_feedback,success);self.onlog('判断学習: '+str(self.last_feedback)+' '+str(success));self.last_feedback=None
    def show_learning(self):
        o=self.obs;self.onlog('Live learned: '+str(self.learner.ranking(o.scene,'explore',ACTIONS)))
        self.onlog('Simulation learned: '+str(self.simlearn.ranking('clear','explore',ACTIONS)))
    def clear_learning(self):
        if messagebox.askyesno('初期化','カテゴリ別学習を消去する？'):self.learner.reset();self.simlearn.reset();self.onlog('学習初期化')
if __name__=='__main__':
    root=tk.Tk();Panel(root);root.mainloop()
