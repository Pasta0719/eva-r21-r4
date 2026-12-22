# EVA R21 Multi 検証版の起動と復旧

この版は分離検証用。旧資料の「今回」はそれぞれの旧リリースを指します。新しい結果は R21-MULTI-JA.md と evidence/multi を参照してください。

## Windows 11
1. 新しい短いパスへ展開。PowerShellで展開先をカレントディレクトリにし、Python 3.12で以下を実行します。
~~~powershell
& .\work\EVA\Setup-Daily.ps1
Copy-Item .\daily-models.example.json .\daily-models.json
~~~
Web機能のセットアップには既存の -WebBrowser オプションがあります。最初の動作検証では -NoWeb を指定します。構成ファイルなしの初回起動は従来のローカルLAMQ（8000番）です。

2. [llama.cppのリリース](https://github.com/ggml-org/llama.cpp/releases)から対応するCUDA版を別ディレクトリに用意し、llama-server.exe --help で router、--models-dir、--models-max、-fa、-ctk、-ctv、--jinja に対応していることを確認します。[サーバー仕様](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md)。専用ディレクトリには対象GGUFだけを置き、モデル側のテンプレートを利用します。両方とも配布元の利用条件、ハッシュとテンプレートを確認して取得してください。
- [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/LICENSE) と [GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF)。Apache 2.0。UD-Q4_K_M と指定の Q4_K_M は区別します。
- [Muse Glimmer 1.5 30B](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B/blob/main/GETTING_STARTED.md) と [GGUF](https://huggingface.co/unsloth/Muse-Glimmer-1.5-30B-GGUF)。リンク先のUnslothカード表示はApache 2.0。公式のQ4_Kは本体17.4 GB、画像用投影器1.9 GB。IQ3_Sの実ファイル、各量子化の必要RAM・VRAM、正確なテンプレート動作は未確認です。例のIDは仮名です。GGUFの重み以外にKVと作業領域が必要です。16GBに全層を載せる想定は置きません。
3. 専用サーバー起動例。別のPowerShellで実行し、既存サーバーのポートを流用しません。実機未検証です。専用サーバーが使用中のときは重ねて起動しません。
~~~powershell
llama-server.exe --host 127.0.0.1 --port 18081 --models-dir D:\EVA-Models --models-max 1 --jinja -c 8192 -np 1 -fa on -ctk q8_0 -ctv q8_0 -ngl 12
~~~
モデルのオンデマンド読込みと退避をサーバーに委ねます。各子モデルへの引数反映はサーバーログで確認します。VRAM不足なら専用サーバーをCtrl+Cで終了し、GPU層数を下げて再試行します。通常のLAMQは停止しません。
~~~powershell
(Invoke-RestMethod http://127.0.0.1:18081/v1/models).data.id
~~~
4. daily-models.json の qwen、glimmer をこの一覧の正確なIDに置換します。context は実際の1スロットの長さ以下、tokens は順にQwenとGlimmerの生成上限です。mode は A（Qwen）、B（Glimmer）、C（分担）、D（既存の性能評価と直前モデルを利用する実験設定）。DはA〜Cの検証後に使用します。切替時は正常終了してから同じ検証プロファイルで再起動します。legacy で元の設定を復元できます。切替済みの状態でファイルだけを削除すると誤接続防止のため起動を拒否します。
5. 実機の制御試験と通常起動は別々に実施します。
~~~powershell
& .\work\EVA\.venv\Scripts\python.exe -B .\Verify-Models.py
& .\Start-Desktop-EVA.ps1 -Python .\work\EVA\.venv\Scripts\python.exe -NoWeb -Profile (Join-Path $PWD 'isolated-daily')
~~~
Verify-Models は共通初期DBのコピーで3巡、各構成で会話→研究→会話を実行します。36件のJSON結果とモデルが一致すれば PASS、通信・形式・値・経路に誤りがあれば FAIL。先行失敗時はDを省略します。表示された verify-*/metrics.jsonl のみを回収します。入力・出力・取得できる思考トークン、試行、総時間、前後のシステムRAMとGPU使用量を記録します。切替やロードを含む総時間であり、各段階の専用計測や成長比較ではありません。失敗時は専用サーバーの対応モデル、テンプレート、コンテキスト、空きメモリを確認し、前の結果を残して再実行します。

## 保護評価・移行
通常の検証プロファイルを後から保護モードへ変換しません。独立した署名元と専用の空の保存先がある場合のみ GROWTH-DAILY-JA.md の保護起動手順を使用します。Test01、既存の鍵や非公開資料は使いません。署名付き独立判定の取り込みは停止後の次回起動時です。資料不足時は保留を維持します。

既存個体へは未適用です。移行検証では正常終了とロック解放後、データベースだけでなく設定や付属ファイルを含むプロファイル全体を別媒体へ複製し、ファイル一覧とSHA-256の一致を確認します。検証はさらに複製したコピーだけで行い、保護モードと署名元を変えません。個体ID、DNA、世代、履歴、能力ID、改善方法IDと再実行結果を比較します。失敗したコピーは隔離し、旧版と未変更の正本で復旧します。既存個体の形式がDailyと一致しない場合は起動を中止し、マーカーの書換えや新規初期化をしません。実データの移行合格判定は未実施です。
