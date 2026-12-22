# R4 引用診断版: Windows実機検証
**Windows PowerShell 5.1で実行します。WSL Bashには貼り付けません。**
ZIPのSHA-256は受領メッセージと照合してから新規フォルダーへ展開します。
この検証は通常Dailyの認知・引用経路だけが対象で、独立評価・採用の試験ではありません。

1. LAMQは既に起動している `127.0.0.1:8000` の `qwen4-35b-a3b` を使用します。起動していなければスクリプトは停止します。LAMQの自動起動、停止、変更は行いません。他のEVAが推論中だとタイミングが変わり得るため、検証は既存個体が稼働していないときに行うのが望ましいです。
2. 展開したフォルダーで、下の1行を実行。Python 3.12が必要です。初回のみ、同梱の既存Setupで新規展開先の依存を準備します。モデルは再取得しません。公開研究は既定でCrossrefに限定します。前回試験の提供元が分かっている場合、起動スクリプトの `-PublicProvider Crossref,Wikipedia,arXiv` を必要な組合せに置き換えてください。

       powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File .\Start-R4-Citation-Diagnostics.ps1

3. 表示された `EVA_R4_CITATION_LOG=` のパスを控え、Dailyの自律研究が進むのを待ちます。以前の拒否が新規個体で必ず再現するわけではありません。終了はEVAの「EVAを正常終了」から行います。
4. 終了後、別のPowerShellでも次で判定行を確認できます。パスには `=` より後ろだけを貼り付けます。

       $log = (Read-Host 'EVA_R4_CITATION_LOG のパス').Trim('"')
       if (-not (Test-Path -LiteralPath $log -PathType Leaf)) {
           Write-Host '診断行はまだありません。自律推論未到達、またはeva.logで書き込み警告を確認。'
       } else {
           Get-Content -LiteralPath $log -Encoding UTF8 |
               ForEach-Object { $_ | ConvertFrom-Json } |
               Where-Object { $_.kind -eq 'citation_assessment' } |
               Select-Object -Last 8 |
               ConvertTo-Json -Depth 10
       }

## 何を確認するか
- `reason_inference` と `citation_assessment` を `request_id` で対応付けます。分割推論は選択と完了が別IDで、引用判定は**返答を採用した推論要求**に対応します。送信前拒否では `sent_to_provider=false` で、出典IDは空です。
- `sent_citation_ids` は最終試行で送信したカテゴリ別ID。 `submitted` はモデルが返した出典IDと引用文。 `rejection_code` は結合に失敗した詳細コード、 `bound_source_id` は成立したIDです。 `not_provided` は引用欄が両方空で、照合未試行です。
- `search_assessment` は直前の検索の試行ID、状態、件数、検索評価。同じターンに評価対象がなければnull。 `no_new_information` と引用拒否は別判定です。
- 診断ファイルは新規 `CitationRun-…` の中だけに作ります。引用本文を含むので共有前に確認してください。実行時ログはZIPに自動追加されません。ログの追加だけで研究や採用は成功扱いになりません。ログ書込み不能時は既存ログに `EVA_R4_CITATION_TRACE_WRITE_FAILED` が出ます。
