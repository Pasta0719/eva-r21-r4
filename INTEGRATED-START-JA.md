# EVA Daily 統合版の起動

展開前にPowerShellで `Get-FileHash .\EVA-R21-Daily-Unified.zip -Algorithm SHA256` を実行し、同名の `.sha256` に記載された値と照合できます。

新しいフォルダーに展開し、WindowsのPowerShellで `work\EVA` を開いてください。Python 3.12を使います。LAMQは既存の方法で起動し、`http://127.0.0.1:8000/v1/models` の `qwen4-35b-a3b` を確認してください。

```powershell
.\Setup-Daily.ps1
.\Start-Daily.ps1
```

新規個体は展開先の `daily-profile` に保存します。同じ個体を再起動する場合は同じ場所を使います。既存個体、Test01、実験用記憶のディレクトリは指定しません。

## 公開調査を許可する場合

```powershell
.\.venv\Scripts\python.exe -m pip install '.[web-browser]'
.\Start-Daily.ps1 -PublicResearch -PublicProvider Crossref,Web -WebFrontend 'https://wiby.me/'
```

専用Edgeは静的な公開検索結果と本文を扱います。検索語は公開資料から選び、対話入力は検索ワーカーに渡しません。その他は同梱の `WEB-TRIAL-JA.md` を参照してください。閲覧に対する承認要求は「管理画面」→「研究・実験」で確認します。

## キャラクター・音声

この修正版の起動時は、デスクトップの独立した立ち絵が先に出ます。音声モデルは既存の旧Mascot用を自動検出します。実行はルートの `Start-Desktop-EVA.ps1` も利用でき、詳細は `DESKTOP-MASCOT-JA.md` を参照してください。認知観測、研究、設定は「管理画面」にあります。「感覚」でローカルの faster-whisper モデル（`model.bin` があるフォルダー）を指定し、「EVAに話しかける」を押して発話します。録音はボタン操作で開始します。ルートの `Start-Desktop-EVA.ps1` で起動すれば、読み上げは旧マスコットのローカルAivisSpeechを使います。「読み上げ停止」または新しい発話で中断できます。自動読み上げは「設定」で有効にします。同じEVAが文字入力・音声入力を処理し、保存された応答・自発発言のIDを使って読み上げます。

```powershell
.\Status-Daily.ps1
.\Stop-Daily.ps1 -Reason '再起動のため（目的をここに書く）'
.\Status-Daily.ps1
```

停止・再起動の手順では `-Reason '目的'` を必ず付けます（理由は `lifecycle.jsonl` に残り、次回起動時に前回なぜ止まったかが分かります）。付け忘れても停止は妨げられませんが、「理由未指定で呼ばれた」と記録されます。緊急停止では止めることを優先して省略して構いません。

`stopped` を確認してから同じコマンドで再起動できます。独立評価の受領・保護付き評価者の操作は `DAILY-OPERATOR-JA.md` と `DAILY-INDEPENDENT-REVIEW-JA.md` を参照してください。

## 学習器のソース変更を隔離して試す

下記は操作用の新規プロファイルと独立評価者用の別領域で行います。現行コードから切り出した学習器の探索選択関数を変更対象にし、実測された学習記録からEVAのローカルモデルが候補を作ります。変更候補が触れられるソース文型は許可した範囲に限ります。評価者のプログラム・秘密鍵・未見正解は候補作成側に渡しません。

```powershell
& .\.venv\Scripts\python.exe .\Run-Learning-Revision.py propose `
    --profile '<停止済みの試験プロファイル>' --out '<新しい候補フォルダー>'
# 下の2工程は、事前に準備した未見資料と秘密鍵を持つ独立評価者が実行
& .\.venv\Scripts\python.exe .\Run-Learning-Revision.py evaluate `
    --proposal '<候補のproposal.json>' --private-corpus '<独立保管の資料>' --out '<新しい評価先>'
& .\.venv\Scripts\python.exe .\Run-Learning-Revision.py approve `
    --review '<評価先のreview.json>' --private-key '<独立評価者のPEM>' --out '<新しい承認先>'
# 冷間起動時に、承認と独立に照合済みの公開鍵を指定
.\Start-Daily.ps1 -MetaApproval '<承認先のapproval.json>' -MetaSigner '<信頼済み公開鍵の16進表記>'
```

資料の形は `tests/daily_meta_comparison_smoke.py` の合成例で確認できます。実評価には未見の課題を別に準備してください。署名済みでも現行ソースのハッシュが違う場合や、精度・継承能力・費用・次の学習への寄与が条件を満たさない場合は読み込みません。保護付き評価のプロファイルには適用できません。採用された試験版を使った学習は `daily-learning-source` の台帳に残ります。再起動時にオプションを外すと現行の学習器を使います。
