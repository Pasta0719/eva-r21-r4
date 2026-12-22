# EVAの会話から公開情報を調べる

Windows PowerShell 5.1で次のブロックを貼り付けます。ZIPと同名の SHA-256 ファイルを Downloads に置き、既存の LAMQ をいつもどおり起動しておきます。Python 3.12とMicrosoft Edgeを使います。

~~~powershell
$zip = Join-Path $env:USERPROFILE 'Downloads\EVA-R21-Daily-Desktop-ConversationWeb.zip'
$sha = [IO.Path]::ChangeExtension($zip, '.sha256')
$expected = ((Get-Content -LiteralPath $sha -TotalCount 1).Trim() -split '\s+')[0]
if ($expected -notmatch '^[0-9a-fA-F]{64}$' -or (Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $expected) {
    throw 'ZIPのSHA-256が一致しません。'
}
$destination = Join-Path (Join-Path $env:USERPROFILE 'Documents') ('EVA-ConversationWeb-' + [guid]::NewGuid().ToString('N').Substring(0,8))
Expand-Archive -LiteralPath $zip -DestinationPath $destination
$app = Join-Path $destination 'work\EVA'
$setup = Join-Path $app 'Setup-Daily.ps1'
& powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File $setup -WebBrowser
if ($LASTEXITCODE -ne 0) { throw 'EVAのセットアップが完了しませんでした。' }
$python = Join-Path $app '.venv\Scripts\python.exe'
$launcher = Join-Path $destination 'Start-Desktop-EVA.ps1'
Write-Host "EVA: $destination"
& powershell.exe -NoProfile -ExecutionPolicy RemoteSigned -File $launcher -Python $python
~~~

立ち絵が起動します。右クリックの「チャット」で文字、左クリックでマイクのオン・オフを切り替えます。音声は既存のAivisSpeechとローカルWhisperを使用します。認識モデルが見つからない場合は、起動前にモデルのあるフォルダーを $env:EVA_WHISPER_MODEL に指定できます。既存版のモデルフォルダーを読み取りで利用できます。

「明日の練馬の天気わかる？」「じゃあ明後日は？」「ところで、ASCII tableって何？」のように話せます。「出典」は立ち絵の右クリックか既存の会話欄に表示されます。読み上げにはリンクが入りません。「最近何を研究してる？」には保存済みの活動を使います。

終了は立ち絵を右クリックして「終了」。もう一度起動するときは、同じ展開先で $launcher と $python を設定し、ブロックの最後の行を実行します。会話からの公開調査を使わずに起動する場合は最後のコマンドに -NoWeb を付けます。待ち時間が長いときは、管理画面の対話に戻り「対話を中断」を使えます。

予報は気象庁が発表する区域単位です。一般調査の対象は営業時間、公式ページ、由来、用語など、公開情報を聞く質問です。Wibyに適切な公開ページが見つからない場合や、本文に答えの根拠がない場合は、その旨を返します。
