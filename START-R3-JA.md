# EVA R21 継続検証版 • Windows 11 / Python 3.12

新しい短いパスへ展開。以前の個体・LAMQ・旧インストール先への上書きや移行は行わない。以下は展開先で初回のみ実行する。モデル、依存パッケージ、サーバー、認証鍵は同梱しない。

~~~powershell
& .\work\EVA\Setup-Daily.ps1
Copy-Item .\daily-models.example.json .\daily-models.json
Copy-Item .\local-run.example.json .\local-run.json
~~~

専用 llama.cpp router の起動例は RUN-MULTI-JA.md を参照。自動起動する場合は展開先の server.json に次の形式で実在する絶対パスを指定。既に127.0.0.1の18081番に専用サーバーがあれば再利用する。IDの照合だけでは起動元を認証できないため専用プロセスであることを確認する。自動起動分は別窓で残るため、実験終了後にその窓で停止する。

~~~json
{"server":"D:\\llama\\llama-server.exe","models_dir":"D:\\EVA-Models"}
~~~

daily-models.json の qwen と glimmer を /v1/models の実際のIDに合わせる。context もサーバーと揃える。初期値8192。長い経験の比較にはメモリが許せば16384で再検証する。A はQwen、B はGlimmer、C は研究・抽出をGlimmer、会話・思考をQwenに分担、D は動的選択。運転中に構成を編集しない。

## 一括実行

Start-Local.cmd を開いて選択、または PowerShell で下記を個別実行。長時間運転中はPCのスリープ、ログオフ、コンソール終了を避ける。Codexの接続は不要。

- .\Start-Local.cmd verify　実モデルで制御課題の疎通を検査。失敗時はログを確認する。
- .\Start-Local.cmd daily　毎回新しい desktop-* で通常画面を起動。
- .\Start-Local.cmd compare　疎通後、同一初期DBの複製から4条件を各3回、各600秒目標で順序をずらして運転。途中でアプリを再生成する。comparison-* の attempts.jsonl と summary.jsonl に試行、時間、トークン、失敗段階、切替、メモリ、前後の指標を保存。回数変更は仮想環境の python.exe -B Compare-Daily.py --trials 4 --seconds 1800 など。Webと保護採点は使わない。
- .\Start-Local.cmd growth　疎通後、growth-* の専用個体で通常Dailyを既定1時間×12回、停止間隔300秒で運転。local-run.json の training_pin と verdict_pin に独立して登録・確認済みの異なる公開鍵を小文字16進64桁で設定する。秘密鍵は置かない。public_research は既定false。許可済みの場合のみtrueでCrossrefを有効にする。
- .\Start-Local.cmd all　compare が正常終了した場合のみ growth に進む。両方の設定が必要。異常時の自動合格・無制限再試行はしない。

growth-* 直下に空の STOP ファイルを作ると対象インスタンスへ停止を要求。終了確認後、STOP を取り除いて .\Start-Local.cmd growth --resume growth-実際の32桁ID で同じ設定から再開。events.jsonl に稼働状況、失敗、依頼、能力、世代の観測記録、progress.json に完了周期、process.log に子プロセス出力を保存。checkpoint は累積スナップショットのため record と epoch で区別する。停止未確認なら再開せずプロセスと profile/daily-status.json を点検する。ログ・DBは個人情報を含み得るため非公開で扱う。

## 独立評価者の運用

学習側へ渡すのは署名済み訓練と判定のみ。隔離した発行担当環境で work/EVA と work/operator を PYTHONPATH に加える。以下は許可済みの受渡し領域を割り当てた場合の書式。各変数は独立担当が指定する。

~~~powershell
python -B work/operator/daily_training_supply.py --requests $requests --reviewed $reviewed --inbox $training --ledger $ledger --issuer $issuer --reviewer $reviewer --policy $policy $sha256 --watch
~~~

requests は profile/evaluation-requests.json の受渡し先、training は growth-* の training への配送先。reviewed は審査者の署名済み資料専用、ledger は発行者の専用ディレクトリ内の台帳ファイル。issuer は隔離された発行用PEM、reviewer は審査者公開鍵。各領域を分離する。台帳側の queue.json と unsigned.json は未審査。独立担当による依頼別の審査と署名、停止中の予約と採点が必要。evaluator/bound_task.py は審査済み資料との一致を検証する部品。署名済み判定を verdicts/依頼ID.verdict.json として返すと次回の停止状態からの起動時に検査する。最終周期後の返送は次の起動まで未反映。監督側は外部審査者を起動しない。既存の境界は DAILY-OPERATOR-JA.md も参照。
