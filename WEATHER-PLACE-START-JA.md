# EVAの天気・地名修正版を起動する

ZIPと同名のSHA-256ファイルをDownloadsに置きます。既存LAMQを通常どおり起動し、Windows PowerShell 5.1に次のブロックを貼り付けます。Python 3.12とEdgeを使用します。前版の標準手順で取得した同じ日本語モデルがあれば、読み取り専用で再利用できます。

~~~powershell
$zip = Join-Path $env:USERPROFILE 'Downloads\EVA-R21-Daily-Desktop-WeatherPlace.zip'
$sha = [IO.Path]::ChangeExtension($zip, '.sha256')
$expected = ((Get-Content -LiteralPath $sha -TotalCount 1 -ErrorAction Stop).Trim() -split '\s+')[0]
if ($expected -notmatch '^[0-9a-fA-F]{64}$' -or (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) {
    throw 'ZIPのSHA-256が一致しません。'
}
$documents = Join-Path $env:USERPROFILE 'Documents'
$dest = Join-Path $documents ('EVA-WeatherPlace-' + [guid]::NewGuid().ToString('N').Substring(0,8))
Expand-Archive -LiteralPath $zip -DestinationPath $dest
$app = Join-Path $dest 'work\EVA'
& powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File (Join-Path $app 'Setup-Daily.ps1') -WebBrowser
if ($LASTEXITCODE -ne 0) { throw 'EVAのセットアップが完了しませんでした。' }
$python = Join-Path $app '.venv\Scripts\python.exe'
$model = $null
foreach ($old in (Get-ChildItem -LiteralPath $documents -Directory -Filter 'EVA-MicRecognition-*' | Sort-Object LastWriteTime -Descending)) {
    $candidate = Join-Path $old.FullName 'work\EVA\models\kotoba-ja'
    $weights = Join-Path $candidate 'model.bin'
    if ((Test-Path -LiteralPath $weights -PathType Leaf) -and
        (Get-FileHash -LiteralPath $weights -Algorithm SHA256).Hash -eq '60d2bc2e33de9d43f2745be09caefe1161acab670f6796d4a750d8d848382b36') {
        $model = $candidate
        break
    }
}
if (-not $model) {
    $model = Join-Path $app 'models\kotoba-ja'
    & $python (Join-Path $app 'Prepare-JapaneseVoice.py') --out $model
    if ($LASTEXITCODE -ne 0) { throw '日本語音声認識モデルの準備が完了しませんでした。' }
}
$launcher = Join-Path $dest 'Start-Desktop-EVA.ps1'
Write-Host "EVA: $dest"
& powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File $launcher -Python $python -VoiceModel $model
~~~

立ち絵のマイクをオンにし、「明日の天気を教えて東京都練馬区で検索」と話せます。「明日の天気は？」と聞いてから「東京都練馬区」と答えることもできます。同名の自治体や矛盾する地名には、都道府県と市区町村を聞き返します。

終了は立ち絵を右クリックして「終了」です。再起動には同じ展開先で最後の行を使います。録音診断はこれまでどおり、診断する回に限って最後の行に -VoiceDiagnostics を追加します。
