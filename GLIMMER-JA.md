# EVAでMuse Glimmer 1.5を使う

## 既定は一番効率がいい状態（mode B: Glimmer単独）

QwenもGlimmerも約11.7〜11.8GBあり、VRAM 16GBには両方同時には
載りません（重みだけで合計約23.5GB）。研究はGlimmer・会話は
Qwenという分担（mode C）は、両サーバーを立てると部分オフロード
になって速度が落ちるため、このPCでは効率が良くありません。

同じRTX 5060 Ti 16GBでの実測では、Glimmer単独が生成44.4対
38.9 tok/s、長文読込1,815対422 tok/s（約4倍）、文脈長32768対
8192で、会話・思考も含めて全部Glimmerの方が速く広く使えます。
そのため既定はmode B（全ての活動がGlimmer）です。Glimmerが
応答しない場合（LAMQを立てたまま等）は、Qwenへ自動で戻って
止まりません。

前提: Windows 11、RTX 5060 Ti（VRAM 16GB）、RAM 32GB。
`daily-models.json` が無ければ今まで通りQwen（LAMQ）だけで
動くので、Glimmerを入れなくても何も壊れません。

## 1. 入手と設定（1回だけ）

リポジトリのルートでPowerShellを開いて実行します。

```powershell
.\Setup-Glimmer.ps1
```

- 素の（無検閲版ではない）IQ3_S GGUF、約11.7GBを
  `C:\EVA-Models` へダウンロードします。入手先は
  AtomicChat/Muse-Glimmer-1.5-30B-GGUF（2026-12-24にファイル一覧で
  `Muse-Glimmer-1.5-30B-IQ3_S.gguf` の存在を確認済み）。
  中断しても再実行で続きから再開します。
- `daily-models.json` を書きます（既定mode B、Qwenは
  `http://127.0.0.1:8000/v1`、Glimmerは
  `http://127.0.0.1:18082/v1`、文脈長はQwen 8192 / Glimmer 32768）。

llama-server本体も自動で入手します。既にある場合はそれを使い、
無い場合は公式llama.cppリリース（ggml-org/llama.cpp）の
Windows x64 CUDA 12.4版とCUDA DLLの2つを
`C:\EVA-Models\llama.cpp` へ展開します。Muse Glimmer 1.5対応は
b10353以降で、それより古い版は入れません。2026-12-24確認時点の
最新はb13679でした。入手に失敗した場合は理由と手動手順を表示
します。`Start-EVA.ps1` でも、llama-serverが無ければ同じ入手を
行ってから起動します。

## 2. 普段の起動（1コマンド）

LAMQのQwenサーバーを止めてから（VRAMを空ける）、これだけです。

```powershell
.\Start-EVA.ps1
```

供給登録、Glimmerサーバーの裏起動（応答待ち最大180秒）、
デスクトップEVA起動までをまとめて行います。Glimmerのモデルが
あって設定ファイルが無い場合は、mode Bの設定も自動で書きます。
明示的に選んだ設定（A/C/legacy）は上書きしません。

LAMQが立ったまま実行した場合は、EVAはQwenへの自動フォール
バックで起動します。Glimmerで使うにはLAMQを止めて再実行して
ください。

個別に起動したい場合:

```powershell
.\Start-Glimmer.ps1 -LlamaServer C:\llama.cpp\llama-server.exe
(Invoke-RestMethod http://127.0.0.1:18082/v1/models).data.id
# muse-glimmer-1.5-iq3s が返れば成功
```

設定は同じGPUでの実測に合わせています: IQ3_S＋Flash Attention
オン＋KVキャッシュq8_0＋推論強度low。Glimmerのテンプレートは
既定で強く考え、思考トークンが生成上限に数えられるため、EVAの
小さい生成枠（意図判定・聞き違い推測・回答合成）では本文が空の
まま上限に達し、止まっているQwenへ落ちて「未接続」と誤表示
されました（2026-12-24実機）。EVA側の送信とサーバー起動の両方で
lowを指定します。サーバーの記録は
`C:\EVA-Models\glimmer-server.log`（起動のたびに開始行を追記し、
llama-server自身も `--log-file` で書きます）と
`glimmer-server.err.log` に残ります。文脈長は既定32768（65536も同カードで
実測されていますが、デスクトップと同居する分だけ余裕が減るので、
32768が通ってから `-Context 65536` を試してください。その場合は
`daily-models.json` の `contexts` の2番目も65536に合わせます）。

## 3. Qwenへ戻す

```powershell
.\Setup-Glimmer.ps1 -Mode legacy -SkipDownload
```

llama-serverを止め、LAMQを起動し、EVAを再起動します。
元のQwen設定が復元されます。

## 4. 他のモード

mode AはQwenのみです。mode C（研究・抽出はGlimmer、会話・思考は
Qwen）は両サーバーが同時に立つ必要がありますが、上記の通り
VRAM 16GBでは部分オフロードになるため既定にはしていません。
mode Dは既存の性能評価による動的選択です。

```powershell
.\Setup-Glimmer.ps1 -Mode C -SkipDownload
```

## 5. QwenとGlimmerを比べる

判定目安を先に固定します。速度は生成tok/sと長文読込、質は
EVA固有課題（手順の順序、条件一致、数値抽出、失敗の構造、
長い経験ログの集計）の正答数です。**Glimmerの質がQwen以上で、
長文読込が速い場合だけ研究経路に使う価値あり**とし、同点なら
切り替え費用を払わずQwenのままにします。既定をmode Bにした
根拠は速度・文脈長の実測であり、質（幻覚の少なさ等）は
この比較で確認してください。

VRAMの都合で1台ずつ測ります。

```powershell
# Qwen（LAMQ起動中）
python .\Compare-Models.py --only qwen > compare-qwen.json
# LAMQを止めてGlimmerを起動してから
python .\Compare-Models.py --only glimmer > compare-glimmer.json
python .\Compare-Models.py --merge compare-qwen.json compare-glimmer.json
```

## 未確認

- 実機でのllama-server起動、VRAM使用量、生成・読込速度。
- Glimmerのチャットテンプレート動作とEVAの構造化出力の相性。
- mode Cで両サーバー同居時の速度（既定にしない理由の一部）。
