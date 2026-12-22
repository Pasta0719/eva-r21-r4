# EVAの聞き取り修正版

更新ZIPと同名のSHA-256ファイルをDownloadsに置き、既存のLAMQを起動しておきます。Windows PowerShell 5.1に次を貼り付けます。Python 3.12とEdgeを使用します。初回だけ新しいフォルダーに依存関係と日本語向け音声認識モデルを取得します。モデルの大きさは約1.52 GBです。認識はローカルで行います。

~~~powershell
$zip = Join-Path $env:USERPROFILE 'Downloads\EVA-R21-Daily-Desktop-MicRecognition.zip'
$sha = [IO.Path]::ChangeExtension($zip, '.sha256')
$expected = ((Get-Content -LiteralPath $sha -TotalCount 1 -ErrorAction Stop).Trim() -split '\s+')[0]
if ($expected -notmatch '^[0-9a-fA-F]{64}$' -or (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) {
    throw 'ZIPのSHA-256が一致しません。'
}
$dest = Join-Path (Join-Path $env:USERPROFILE 'Documents') ('EVA-MicRecognition-' + [guid]::NewGuid().ToString('N').Substring(0,8))
Expand-Archive -LiteralPath $zip -DestinationPath $dest
$app = Join-Path $dest 'work\EVA'
& powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File (Join-Path $app 'Setup-Daily.ps1') -WebBrowser
if ($LASTEXITCODE -ne 0) { throw 'EVAのセットアップが完了しませんでした。' }
$python = Join-Path $app '.venv\Scripts\python.exe'
$model = Join-Path $app 'models\kotoba-ja'
& $python (Join-Path $app 'Prepare-JapaneseVoice.py') --out $model
if ($LASTEXITCODE -ne 0) { throw '日本語音声認識モデルの準備が完了しませんでした。' }
$launcher = Join-Path $dest 'Start-Desktop-EVA.ps1'
Write-Host "EVA: $dest"
& powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File $launcher -Python $python -VoiceModel $model
~~~

立ち絵を左クリックしてマイクをオンにし、普通の声で「明日の天気を教えて」と話します。場所を聞かれたら、読み上げが終わってから「練馬区」と答えます。対象日の予報の読み上げまで確認してください。別の地名を含む質問と、普段の雑談も声で試せます。終了は立ち絵を右クリックして「終了」です。再起動は同じ展開先で最後の行を実行します。

## 録音診断

診断する回だけ、起動コマンドの最後に -VoiceDiagnostics を追加します。立ち絵のマイク表示に「録音診断」が加わります。通常起動は診断がオフです。診断中に認識へ進んだ発話は、新しい展開先の work\EVA\daily-profile\voice-diagnostics に最大24件残ります。

- captured.wav は選ばれた発話区間のマイク音です。
- asr.wav は認識器に渡す直前の音をサンプル単位で保存したものです。
- capture.json には音声区間の位置、ピーク、モデルフォルダーが入ります。

語頭・語尾が入っているか、読み上げ音が混ざっていないかは、まずこの2つのWAVを聞いて確かめられます。WAVはローカルに残るため、必要なものだけ手元で保管してください。診断を止めるにはEVAを終了し、-VoiceDiagnostics なしで起動します。

同じ音声をモデル間で比較するには、work\EVA\Compare-VoiceModels.py を使います。入力は [{"id":"take1","wav":"診断フォルダー/asr.wav","expected":"実際に話した文"}] 形式のUTF-8 JSONで、wavはJSONのフォルダーからの相対パスです。--current と --candidate でモデルフォルダーを指定します。--manifest と --out は入力マニフェストと新しい結果JSONです。
