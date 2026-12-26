# EVA Daily 修正版の使い方

新しいフォルダーにZIPを展開し、Windows PowerShellで展開先の `work\EVA` に移動します。Python 3.12を使用します。LAMQを既存手順で起動し、Windowsの `http://127.0.0.1:8000/v1/models` に `qwen4-35b-a3b` が表示されることを確認します。

```powershell
.\Setup-Daily.ps1
.\Start-Daily.ps1 -PublicResearch
```

既定の保存先は展開した `work\EVA\daily-profile` です。別の新規プロファイルには `-Profile` で絶対パスを指定します。同じパスを起動・停止・状態確認のすべてに使用します。既存個体・Test01のフォルダーは指定しません。

```powershell
.\Status-Daily.ps1
.\Stop-Daily.ps1 -Reason '再起動のため（目的をここに書く）'
.\Status-Daily.ps1
# stage が stopped になったら、同じ保存先から冷間再開
.\Start-Daily.ps1
```

停止・再起動の手順では `-Reason '目的'` を必ず付けます（コンソールからでもSSH経由の作業でも同じ）。理由は `lifecycle.jsonl` に残り、次回起動時の `previous_exit` で前回なぜ止まったかが分かります。付け忘れても停止自体は妨げられませんが、「理由未指定で呼ばれた（`reason_status=not_provided`）」と記録されます。緊急停止では止めることを優先して省略して構いません。

公開検索は `-PublicResearch` の指定だけで、Crossref・Wikipedia・arXivと一般Web検索（既定はDuckDuckGo→日本語Wikipedia→Wibyの順。Bing・Yahoo! JAPAN・Braveはrobots.txtが自動取得を許可していないため使わない）がすべて有効になります。絞る場合は `-PublicProvider Crossref,Wikipedia` のように明示し、検索先を変える場合は `-WebFrontend` で承認済みHTTPS検索ページを指定します。公開側の実行、検索語、取得資料は受領済みの公開情報と公開側の時間・履歴から決まります。私的な対話や独立資料は検索ワーカーに渡しません。各提供元とも固定宛先の読み取りのみです。この別プロセスは同じOSユーザーで動きます。

## 関連判定（リランカー）

取得資料は、意図（EVA自身の対象命名＋検索語。不足の汎用語は判定文に入れない）との関連をローカルの cross-encoder（mmarco-mMiniLMv2-L12-H384-v1 公式ONNX quint8 AVX2）で判定してから充足に数えます。関連あり（sigmoid 0.50以上）だけが充足・連想種・意図紐付け取り込みに使われ、境界（0.02以上0.50未満）は充足保留でEVAの判定待ちに入り、無関係（0.02未満）は充足にも連想種にも意図紐付けにも使われません（切り離した蓄積のみ）。モデルが無い・読めない・timeoutの判定不能時は充足にせず、蓄積と連想検索は続け、状態表示に理由が出ます。話題が近い別対象・別年の近接ミスは関連ありを通ることがあるため、対象・年の一致確認は別に必要です。

境界資料は通常の活動行列とは別の専用枠で判定されます。同じ意図の候補はスコア上位2件までが判定待ち（全体で8件まで）、次点は保留として空きが出たらスコア順に繰り上がります。判定は意図・資料抜粋・判定欄だけの軽い1回推論で、全候補分の判定と原文引用が必須です。引用が照合できない判定は理由付きで差し戻され再提示されます（最大3回、超えると期限切れで充足にはなりません）。判定待ち・保留の間その意図は再検索されず、期限は24時間で、期限切れ件数は状態表示に出ます。

モデル配置（保存データはDドライブ）:

```powershell
$env:EVA_RERANKER_MODEL_PATH = 'D:\EVA\models\reranker\mmarco-mMiniLMv2-L12-H384-v1\model_quint8_avx2.onnx'
$env:EVA_RERANKER_TOKENIZER_PATH = 'D:\EVA\models\reranker\mmarco-mMiniLMv2-L12-H384-v1\tokenizer.json'
# 任意: $env:EVA_RERANKER_THRESHOLD_HIGH = '0.50'; $env:EVA_RERANKER_THRESHOLD_LOW = '0.02'
.\Start-Daily.ps1 -PublicResearch
```

依存は `onnxruntime==1.32.0` と `tokenizers==0.22.2`（`work\EVA\pyproject.toml` に固定済み。較正時の版）。環境変数は公開レーンの子プロセスへ継承されます。

## 独立評価資料の受け入れ

通常の公開研究が根拠を引用し、学習不足と計画を形成したとき、プロファイルに `evaluation-requests.json` が現れます。適格な資料が届くまで該当の研究だけを保留します。他の研究や対話は継続できます。

独立評価者の判断で事前に信頼したEd25519公開鍵を、16進64文字で指定します。受領ディレクトリは現在のプロファイルとは別の、利用者が管理するローカルフォルダーです。署名秘密鍵や評価専用の元資料は、独立評価者の権限下に置きます。

```powershell
.\Start-Daily.ps1 -PublicResearch `
  -EvaluationInbox 'D:\EVA-Evaluation-Delivery' `
  -EvaluationSigner '<独立評価者の公開鍵の16進表記>'
```

EVAは研究への紐付け、個体、期限、署名、分割、重複を確認し、すべての登録が揃ってから通常の認知セッションを再開します。訓練、評価、再利用は既存の型付きDSL・独立評価の経路を使います。比較用の別資料も届いていれば、Bの実行にAが使われたか、同じ探索条件でAを除くと結果が変わるかを記録します。同点・負の結果・依存不明では成長への正の寄与を認定しません。

### 人による毎回の資料入力を省く

同梱の `work/operator/daily_evaluation_supply.py` は独立評価者側で動かします。承認済みコーパスがあれば、研究依頼の来歴と型・課題が一致する素材を予約し、署名して受領先に発行します。前に使った評価例を再発行しません。ファイル交換は利用者が許可した経路を使います。初回準備には信頼できる評価者、来歴を審査済みのコーパス、評価者専用台帳が必要です。該当しない依頼やコーパス枯渇時については独立側で補充・審査が必要になります。EVAの回答から独立評価の正解を生成する経路は設けていません。

```powershell
# 独立評価者の端末・権限で実行。作業ディレクトリはZIPルート
$env:PYTHONPATH = (Resolve-Path '.\work\EVA').Path
python .\work\operator\daily_evaluation_supply.py --watch `
  --requests '<認可された依頼ファイル>' --pool '<独立評価者専用コーパス>' `
  --inbox '<EVAへ受け渡す場所>' --ledger '<独立評価者専用のSQLite>' `
  --private-key '<独立評価者のPEM秘密鍵>'
```

コーパスの `catalogue.json` は `approved_files` に `*.dataset.json` とSHA-256の対応を持ちます。各素材は `research_anchors`（根拠となるEVAの出典ID）、`non_exposure_attested: true`、`provenance`（分割ごとに異なる出所）、`material`（既存の `eva-observed-examples/1` の3分割）、任意の `comparison`（分割と独立した出所の評価表）を持ちます。素材の審査と鍵を通常稼働用フォルダーに移す必要はありません。供給者とEVAが同一OSユーザーで鍵を共有する状態では、OS権限で分離できません。

## 運転の観察

- `daily-status.json` は稼働・許可・依頼受付・バックアップの状態、`daily-health.jsonl` はDB、WAL、バックアップ、ログ、RSS、索引、最近の対話所要時間、復旧回数の記録です。
- `public/state*.json` に提供元ごとの休止や次回試行時刻を記録します。公開資料が増えないときは待機し、同一資料から追跡イベントを量産しません。
- ソースと検証結果は `CONTENTS.sha256` で確認できます。独立評価の元データやEVAの試験DBは配布ZIPに入れていません。
- キャラクターと音声には途中の変更も含みます。今回優先したのは成長・履歴・研究重複で、旧音声との互換性や実マイクでの通し会話の判定は継続作業です。
