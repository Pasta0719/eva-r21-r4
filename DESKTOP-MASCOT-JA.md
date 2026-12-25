# EVA Daily：旧デスクトップ表示
起動は ZIP 直下の Start-Desktop-EVA.ps1 ひとつです。別フォルダーに展開し、旧版を上書きしません。元の試用版と同時起動させないでください。LAMQはそのままです。

デスクトップ版は通常版（work\EVA\Start-Daily.ps1）と同じEVAで、マスコット表示とAivisSpeechが付いたものです。起動条件も通常版と揃えてあります。

- 公開資料は通常版と同じ4提供元（Crossref・Wikipedia・arXiv・Web検索）が既定で開きます。絞る場合は -PublicProvider、止める場合は -NoWeb を付けます。
- 評価供給は、D:\EVA\EVA-Eval に受領箱と発行者公開鍵が用意されていれば既定で接続されます。自己書き換えは <評価ルート>\self-rewrite があれば既定で接続され、起動前検証も通常版と同じです。明示する場合は -EvaluationRoot / -SelfRewriteRoot、切る場合は -NoEvaluation / -NoSelfRewrite を付けます。プロファイルは -Profile で通常版と同じものを指定してください（EVA_PROFILE 等の環境変数でも渡せます）。
- 例: `powershell.exe -NoProfile -ExecutionPolicy Bypass -File .\Start-Desktop-EVA.ps1 -Profile 'D:\EVA\EVA-Test\profile-20261223b' -EvaluationRoot 'D:\EVA\EVA-Eval' -SelfRewriteRoot 'D:\EVA\EVA-Eval\self-rewrite'`

- 起動時に v3.2 の絵がデスクトップに出ます。常設の操作パネルはありません。
- 左クリックでマイクON/OFF。起動時はOFF。ONでは発話と無音を検出し、同じEVAと音声対話を続けます。読み上げ中は自己音声の拾い込みを避けて録音を休みます。
- 右クリック → チャットで文字入力。発話停止、拡大・縮小、中央移動、終了も右クリック。ドラッグで移動できます。
- AivisSpeechと旧Whisperを再利用します。Windows標準音声には切り替えません。旧版の話者設定（Downloads\EVA-Mascot-v3.2\voice.json、無ければ v3.1）は起動時に解決して明示的に渡し、従来どおり読み取り専用です。見つからない場合は別の声でしゃべらず起動を止めます。場所が違う場合は -VoiceConfig <path>、既定の話者でよい場合は -AllowDefaultVoice を付けます。
- v3.2 の絵・リグ・描画の構成を復元しました。旧デモ、旧音声設定画面は移植していません。
- 評価供給を接続しても、対話での公開情報の検索はオフになりません（検索語は公開の質問だけから作り、私的な語は送りません）。保護付き学習モードだけは従来どおり除外です。
- 今回の表示・操作試験はLinuxのQtと模擬録音・模擬応答です。Windows実マイク・実35Bとの往復は未検証です。
