# K16-VRC-Companion v0.1 (2026-12-27)
## 起動
K16の `C:\Users\xnh1-k16\K16-VRC-Companion\Start-Companion.cmd`。
既存の vrc-private-captions Python 3.13 venv / faster-whisper-base / Muse 30B / chibi-tts / Qwen3-VL 2Bを再利用します。PyAudioWPatch 0.2.12.9はこのフォルダの deps のみに導入。既存プロジェクトを書き換えていません。
モデルのロードはユーザーが会話を開始し、最初の質問を送ったとき。VRAM/DRAM余裕をチェックし、足りなければ開始しません。自分が起動したMuseのみ停止・15分で自動停止。既存サービスは終了しません。

## 本人との会話（必ず招待制プライベートインスタンスで本人だけ）
1. VRChatの公式OSCを有効化（Chatbox用）。本人とAIアカウントだけの場で、AIとローカル処理について周知する。第三者が入ったら停止。
2. パネルでプライベート確認にチェックし「会話開始」。初期状態ではマイクOFF。
3. 入力は実マイク、または LB から対象のWASAPI出力を明示選択する。LBは選ばれた出力の**全音声**を拾うため、本人の声以外（他アプリ、第三者の会話）が混じる場合は使用しない。
4. ローカル出力先がマイクループしない別デバイスなら音声返信を選択可能。LB入力時はエコー抑制のため音声返信不可、OSCチャットボックスを選ぶ。AI Muse とラベルが付き、4秒未満は再送しない。現在Windowsに物理/仮想入力デバイスが見当たらないため、VRC内の音声送信は未接続。VRC内音声回答には別の音声入力ルーティングが必要。
5. 聞き取り開始、必要なら連続会話。15分で停止、緊急停止または「止まって」。モデル応答の失敗で自動停止。録音・画像・生の会話本文をディスクに保存しない。画面フレームは本人が明示選択したPNG/JPGのみ、VLMで一般的な地形を判断。自動撮影・他者の識別はしない。
6. 実機移動は現在提案のみ。Skydiveの継続観察と入力が復旧するまで、実機では自動移動・公共インスタンスの徘徊は有効化しない。

## 自律判断・学習
観察→目標分類→許可行動集合→Museの制約付き選択→行動→結果検証→経験更新。
模擬経路では閉ループで移動と方向転換を繰り返し、成功/失敗をSQLiteの状況・目標・行動別カウントに更新。本人が「判断○ / ×」で実機提案・会話の評価を入力可能。模擬の経験と本人評価は別DB。Beta事前分布 (成功+1)/(試行+2) で行動の優先順位を算出し、失敗3回以上かつ0.35未満はその状況で抑制。安全制約を学習が無効化することはない。学習はモデル重みの再訓練ではない。
OSC入力アダプタは許可アドレスのみ、最大0.25秒の短いパルス後にゼロを2回送信。ただし実機自動移動は接続無し。模擬・ローカルテストで検証。
VRChat公式 https://docs.vrchat.com/docs/osc-as-input-controller / https://hello.vrchat.com/legal / https://hello.vrchat.com/community-guidelines
## テスト
`python -B -X utf8 test_core.py` 16件（480状況組合せ、学習、停止、反復防止、データ検証）。`test_integration.py` は自身のTk GUI・OSCローカルUDP・模擬学習の試験。VRChatには送信しない。`smoke_local.py` は既存合成音声からASR、TTS往復。個人音声を使用しない。`runtime.py` は空きメモリ確認後にMuseの一時ロードと会話/TTSを試験、起動した分のみ停止する。

## 実測結果
- 16テスト成功（480の状態組合せ）、GUI初期マイク停止/本人同意/停止、WASAPI loopback検出、localhostの実UDP送受信（VRChatへは送っていない）。
- 模擬経路8手でゴール、前進成功6/6、Beta補正した信頼値0.500→0.875、実機経験は混ぜない。
- 既存合成音声 日本語・英語のASRが非空（初回3.06秒、英語1.17秒）。TTS合成0.21秒、そこからASR1.09秒。ただしこの試験は固有名Museが正しく起こせず、完全一致の保証なし。
- 実測音声往復：合成質問「こんにちは、今日は何をしたい？」→認識「こんにちは、今日は何をしたい?」→Muse「まずは、今日の予定を教えて。」→TTS WAV 117804 bytes。質問TTS+ASR 2.81秒、Muse 9.44秒、返信TTS 0.15秒。モデルロード別19.3秒。
- 別試験でMuse挨拶6.65秒、文脈質問16.65秒、TTS0.04〜0.38秒。以前の長いJSON方式は時間切れ、短い例提示で改善。実際の応答は質問によって変動。
- 実Museで模擬clear/edgeの行動判断、両方observe（安全に停止して情報を要求）。VLM 2Bで合成画面を入力、7.48秒でobstacle/信頼0/前進不可。実機の画面認識精度や自律歩行は未検証。
- LBは端末の選択出力全体を拾う。プロセス単位・話者単位の隔離保証なし。実VRCでは本人のみのプライベート試験が必要。VRC内音声送信用仮想マイク未接続。

## v0.2 基本操作カリキュラム
公式操作ドキュメントに基づく15課題（歩行/ジャンプ/ジャンプ不能/物体操作/エモート、Quick/Main Menu/Respawn、World検索/招待制移動/ロード失敗/Home、所有アバター閲覧/本人承認切替/失敗時復帰）。状態は模擬UIのセマンティックな画面・観察、操作は許可された候補のみ。実機のメニュー位置や座標を推測しない。
Q-learningで7,500エピソードを学習、学習前のランダム選択57/1,500に対し、別シード・25%の割り込みモーダルがある評価で1,500/1,500。さらに別シード・30%割り込み評価1,050回の集計テスト、危険操作除外/確認順/ロード中操作禁止など10件合格。これは定義した模擬状態機械内の成績で、VRChat実機の成功率ではない。
学習済みQ値・評価・公式資料リンクは basic-skills-policy.json。会話中に「ワールド移動」「アバター変更」などの指示を受けると、学習済みの手順をパネルに提案する。実機へのJoinやChange Avatar、操作の自動送信は行わない。本人の確認を無視しない。起動中の旧パネルは閉じて Start-Companion.cmd を開き直すと更新反映。
CLI: python -B -X utf8 basic_training.py --train （学習を再実施） / --query "アバター変更" （手順提案） / test_basic_training.py。

## v0.3 アバター存在認識・落下/衝突回避
- Qwen3-VL 2Bは本人が選択した画像の一般的なゲームアバター（匿名の存在と座標、個人認識なし）、床の連続性、壁、落差、メニューを解析。存在が不明なとき焦点を絞って再質問し、存在あり・座標なしのときだけ0〜1000の矩形座標を追加取得。欠測、不正値、古い観察、距離未測定を安全と扱わない。
- 仮想地形の0.25mグリッド、アバター半径0.35m、足場端余裕0.50m、最大段差0.20m、最大傾斜30°（すべて模擬パラメータ）。未知地形・落差・壁を膨張させ、A*で経路計画。アバター周囲1m（模擬）の距離と0.7秒先までの移動予測も含め、足場と衝突回避を各ステップ再確認。
- 連続反応制御: 0.5秒以上古いメトリック観察、重複/逆順フレーム、予想外位置変化、2回連続の進捗無し、開路無しは停止。予測・再計画の動作は模擬のみ。RGB画像だけで距離や床を保証できないため、実際のVRChat自動移動は無効のまま。
- ナビゲーション15回帰テスト合格、1,000ランダム地形で605経路/395安全停止、経路上19,093セルの独立した壁・基礎足場・移動障害半径検証は違反0。静的デモ47移動/11.75m、最小アバター中心距離2.5m、閉ループ動的デモ47ステップでゴール。
- 実VLM試験（合成画面のみ）: avatar_wallで匿名アバター存在yes・有効形式bbox1・他の地形不明、33.66秒で停止側。崖画像はfloor no/drop yes、avatar unknown、10.84秒で停止。座標精度・判定精度の定量化・ライブ映像・VRC実機は未検証。VLMはこの構成ではリアルタイム衝突回避には遅い。連続的な低遅延で確認済みの距離/地形入力を別途必要とする。
- navigation-preview.png は単独の模擬地形計画図（緑=通行可能、濃色=不明/崖、赤=壁、茶=緩衝域、橙=アバター回避範囲、水色=経路）。
- 次回パネル起動で「回避デモ」・手動フレーム判定有効。実機歩行の開始、公開ワールドへの自動移動、個人追跡は行わない。

## v0.4 教育・評価（実機制御OFF）
- Skydiveの17:40実機報告を training-evidence.json に分離。Muse制御の成功数に加えない。
- 実機教育順: 平坦な招待制スペース・本人同席 → W/A/D・停止 → 視点 → Esc/R → 所有アバター切替 → ワールド移動・到着確認。Space、CP、WARP、MAPは未確認。
- OSC軸は中立0が到着するまで保持。仮想受信機で独立タイマー、判断停止、全neutral欠落を評価。実機の短いパルス・中立復帰・手動停止確認まで歩行OFF。学習は安全ゲートを上書きしない。
- アバター変更は outgoing /avatar/change を要求後の期待IDと新しい描画/UIで照合。誤ID・時間切れ・旧画面は成功扱いしない。
- 公式: https://docs.vrchat.com/docs/osc-as-input-controller ; https://docs.vrchat.com/docs/osc-avatar-parameters ; https://docs.vrchat.com/docs/osc-overview
- academy.py/test_academy.py は仮想受信機と偽transportのみ。実機入力なし、モデル重み更新なし。タグと差分コミットを保持。SQLite・実行データ・依存物は追跡しない。


## v0.5 非LLM制御・ブラウザモニター
- classical_agent.py: 有限状態機械 + Q学習手順 + A*。観察鮮度、孤立インスタンス、課金/未知UI、世界とinstance照合、別所有アバター、距離/中立復帰の安全ゲートを独立評価。行動は提案のみ。
- Start-Dashboard.cmd または `python -B -X utf8 dashboard.py` で http://127.0.0.1:8765/ 。閲覧専用、ループバックのみ、マイク・キャプチャ・OSC操作を開始しない。学習進捗・シナリオ経路・Q値・匿名化された実機観察を表示。
- `python -B -X utf8 dashboard.py --snapshot` で単一HTMLを生成。実機入力/LLM未接続、模擬ケースのみ。スナップショットはローカル閲覧/配布用。

### v0.5.1: Optional LAN read-only monitor
Default remains loopback. For a trusted directly connected RFC1918 LAN only, launch `python dashboard.py --lan-ip <local IPv4> --lan-cidr <connected subnet>`. Both parameters required. The server binds just that interface, validates both peer subnet and Host, and provides no input, microphone, credentials or filesystem endpoints. Never forward ports publicly. Do not run two listeners on the same address.
