# EVAでMuse Glimmer 1.5を使う

Qwen（日常・試行錯誤）とGlimmer（重い研究: 長期経験の横断分析、
能力間の依存発見、学習方法の検討、失敗の構造分析）を使い分ける
ための手順です。

前提: Windows 11、RTX 5060 Ti（VRAM 16GB）、RAM 32GB。
VRAMにはどちらか一方しか載らないため、**サーバーを載せ替えて**
使います。`daily-models.json` が無ければ今まで通りQwen（LAMQ）
だけで動くので、Glimmerを入れなくても何も壊れません。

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
- `daily-models.json` を書きます（mode B、Qwenは
  `http://127.0.0.1:8000/v1`、Glimmerは
  `http://127.0.0.1:18082/v1`、文脈長はQwen 8192 / Glimmer 32768）。

llama-server本体は別途必要です。llama.cppのリリース
（https://github.com/ggml-org/llama.cpp/releases）からCUDA版を
入手してください。Muse Glimmer 1.5対応は2026年12月以降の
ビルドが必要です（実機未確認）。

## 2. GlimmerでEVAを動かす

1. LAMQのQwenサーバーを止める（VRAMを空ける）。
2. 別のPowerShellでGlimmerを起動し、窓を開けたままにする。

```powershell
.\Start-Glimmer.ps1 -LlamaServer C:\llama.cpp\llama-server.exe
```

設定は同じGPUでの実測に合わせています: IQ3_S＋Flash Attention
オン＋KVキャッシュq8_0。文脈長は既定32768（65536も同カードで
実測されていますが、デスクトップと同居する分だけ余裕が減るので、
32768が通ってから `-Context 65536` を試してください。その場合は
`daily-models.json` の `contexts` の2番目も65536に合わせます）。

3. 確認:

```powershell
(Invoke-RestMethod http://127.0.0.1:18082/v1/models).data.id
# muse-glimmer-1.5-iq3s が返れば成功
```

4. EVAをいつも通り起動する。mode Bでは全ての活動がGlimmerに
   行きます。起動時のモデル確認もGlimmer側だけを見ます。

## 3. Qwenへ戻す

```powershell
.\Setup-Glimmer.ps1 -Mode legacy -SkipDownload
```

llama-serverを止め、LAMQを起動し、EVAを再起動します。
元のQwen設定が復元されます。

## 4. 活動で使い分ける（mode C）

```powershell
.\Setup-Glimmer.ps1 -Mode C -SkipDownload
```

研究・抽出（research / extract、学習セッションと資料・経験を
伴う推論）はGlimmer、会話・思考（chat / think）はQwenへ行きます。
両サーバーが同時に立っている必要があります。VRAM 16GBでは
どちらかの部分オフロードが要るため、速度は実機で確認して
ください。Glimmer側が応答しない場合、研究経路はQwenへ
自動で戻ります（止まりません）。

mode AはQwenのみ、mode Dは既存の性能評価による動的選択
（A〜Cの検証後に使用）です。

## 5. QwenとGlimmerを比べる

判定目安を先に固定します。速度は生成tok/sと長文読込、質は
EVA固有課題（手順の順序、条件一致、数値抽出、失敗の構造、
長い経験ログの集計）の正答数です。**Glimmerの質がQwen以上で、
長文読込が速い場合だけ研究経路に使う価値あり**とし、同点なら
切り替え費用を払わずQwenのままにします。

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
- mode Cで両サーバー同居時の速度。
