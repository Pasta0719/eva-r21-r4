独立レビューとの運用契約

供給CLIの `--reviewed-dir` と `--reviewer-public-key` を明示的に併用します。公開鍵は配布物やEVAから得られた値ではなく、独立レビュー担当から別経路で設定します。供給側署名鍵と同じ鍵は拒否されます。独立レビュー領域は評価者にのみ書込みでき、EVAから読めないよう運用環境でOS権限を分ける必要があります。

レビュー担当は、対象個体・依頼、出所、正答の独立計算、分割、未提示条件を審査してから、承認した下書きに対する署名を作ります。供給側では、依頼IDを名前に使う `<request>.review.json` の封筒を読みます。封筒は `draft`（下書き）、`approval`（形式 `eva-daily-reviewed-material/1`、`request`、`identity`、`candidate_sha256`、`decision: approve_independent_material`）、`signature`（既存の正規JSON表現に対するEd25519署名、hex）を含みます。生の評価資料と承認署名は公開領域へ置かないでください。供給直前には既存の実モデル入力照合を適用し、衝突した資料は渡しません。

ここで確認するのは、独立レビュー済み資料を実際に取り込む接続です。独立レビュー機関の構成、任意テーマの資料自動作成、実35Bの自律成長、物理的な権限分離の実地確認は、この試験だけでは実証しません。

通常運用の署名は、供給常駐とは別プロセス・別鍵の自動レビュアー常駐
（`work/operator/daily_supply_auto_review.py`、タスク
`EVA-Evaluation-Reviewer`）が行います。有効化は運用者の明示行為
（`daily_supply_provision.py --authorize-auto-review`、または
`--authorize-all`）で書かれる standing 授権ファイル
（`reviewer/auto-review-standing.json`）によります。自動レビュアーは、
対象個体・依頼・standing policy への束縛、正答の独立再計算、分割と
保護入力の原子分離、答えの多様性、露出目録との照合をすべて再検査し、
通った下書きだけに署名します。落ちた下書きは理由コード付きで拒否され、
署名されません。内容で落ちた下書きは `reviewer/refused/` へ隔離され、
供給側が種を変えた新しい候補を作り直します（同じ下書きが拒否され続けて
止まることはありません）。同じ依頼で5回拒否されると供給は止まり、
キュー理由 `auto_review_refused:<理由>` として見える形になります。
人間が毎回署名する必要はありません。手動の確認フレーズ
署名（`Review-Supply.ps1`）は点検・手動用として残ります。
