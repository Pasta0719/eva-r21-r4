# EVA Daily / 供給経路と最終回帰の検証版

このZIPは、実運用向けの独立承認済み資料が揃った状態を模擬し、独立側CLIで資料を署名・予約してから、EVAで採用・継承・寄与比較を行う経路を検証する版です。実運用用の非公開評価資料・秘密鍵・既存個体の状態は収録しません。実35Bの判断や公開Webの到達性はこの回帰で実証しません。

## Windows回帰：1回の貼り付け

配布時の外部SHA-256とZIPを照合し、別フォルダーに展開します。Windows PowerShellで**展開したフォルダーの直下**に移動します（`verify_eva.py` と `DAILY-REGRESSION-SELECTION.txt` がある場所）。既存EVA、LAMQ、Test01は起動・変更しません。

```powershell
& {
    $ErrorActionPreference = 'Stop'
    $src = (Get-Location).Path
    $venv = Join-Path $HOME 'EVA-Daily-Review-452e26b7\work\EVA\.venv'
    $python = Join-Path $venv 'Scripts\python.exe'
    $deps = Join-Path $venv 'Lib\site-packages'
    if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'テスト専用Pythonが見つかりません。' }
    $tests = @()
    foreach ($target in (Get-Content -LiteralPath (Join-Path $src 'DAILY-REGRESSION-SELECTION.txt'))) {
        if ($target -notmatch '^(tests|reference-tests/parent)/test_[A-Za-z0-9_]+\.py$') { throw "不正な試験指定: $target" }
        $tests += @('--test', $target)
    }
    $logs = Join-Path (Split-Path -Parent $src) ('EVA-Daily-Regression-' + [guid]::NewGuid().ToString('N').Substring(0,8))
    & $python -B .\verify_eva.py --tree $src --deps $deps --out $logs @tests --boundary 'Windows final regression; fixture LAMQ and evaluator; no owner state or live model'
    if ($LASTEXITCODE -ne 0) { throw "回帰試験に失敗しました。ログ先: $logs" }
}
```

結果欄 `pytest exit=0, inputs unchanged=True` を確認します。このコマンドには過去のPreview選択試験も含まれています。旧Cの保存アーカイブがないときのスキップは、新しいC経路の合格に含めません。

## 実35B観察に進む前の条件

資料の出所と課題定義、独立承認、実機の評価者・EVAプロファイルの分離を確認してください。試験用署名鍵を運用に流用したり、出荷済みの別個体向け資料を移植したりしてはいけません。運用の受領先・信頼済み公開鍵・独立供給のCLIについては `DAILY-OPERATOR-JA.md` と `DAILY-INDEPENDENT-REVIEW-JA.md` を参照してください。供給側に対応資料がなければ、その研究は保留です。題材、検索語、正解は実モデルへ与えません。

実35Bの合格は、自ら選んだ研究からAを獲得し、冷間再開後の別研究BでAの有無を独立比較し、正の寄与とB採用・Cでの実利用を同じ試行系列で確認できた場合です。起動・公開資料取得だけでは合格ではありません。

### 回帰範囲と既知の除外
`DAILY-REGRESSION-SELECTION.txt` は前回の既存回帰セットと、この変更に関係するDaily試験の30ファイルです。すべてのファイルを無指定で収集した結果ではありません。現行基点に再現資料がない旧試験 `tests/test_cold_autonomous_research_start.py` と `tests/test_matched_research_projection.py` は選定外です（補助モジュール不在で全ファイル収集は停止）。未実行を合格扱いしていません。
