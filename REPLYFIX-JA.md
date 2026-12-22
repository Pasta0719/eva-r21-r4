# 立ち絵の通常会話：下書き混入の修正

MicFixの実機では、立ち絵からの自動録音とEVAへの入力が成立しました。別の問題として、通常会話の最終本文に回答の下書きが混入しました。推論基盤の独立した reasoning 欄は以前から表示していませんが、旧通常会話は本文欄の自由文を最終回答とみなしていました。実機のHTTP応答原本は未取得です。

修正版は通常会話を reply 一項目として構造化し、露出した下書きの兆候を検査します。不適切な出力は断片を切り貼りせず、ローカルモデルなら元の入力から通常の応答期限内で再試行します。公開できない出力は、会話履歴・立ち絵・読み上げに渡しません。過去の履歴ファイルの書き換えはありません。根拠付き経路にも下書き検査を加えました。短い日常会話で生成前に打ち切られる事例への対策として要求予算を1300から2200へ調整しました。実際の上限は既存の配分に従います。自然さ全般や実35Bでの改善は未確認です。

## Windowsでの確認
MicFixの立ち絵を右クリックして終了し、新しいフォルダーにZIPを展開、ZIP直下の Start-Desktop-EVA.ps1 を起動します。既存の共通Python、Whisper、Aivis、LAMQを利用します。新規試用プロファイルであり、旧プロファイルを変更・移管しません。見た目と操作、マイク自動検出、Web検索設定は変更しません。

MIC ONで「こんにちは」と言い、日本語の完成した返事だけが立ち絵・履歴・読み上げに出るかを見ます。続けて「最近気になっていることは何ですか」と聞けます。下書き・候補の列挙が出れば再現です。返答が失敗した場合、下書きが出なかったことと会話できたことは区別します。

## 回帰（分離Linux・模擬モデル）
```sh
QT_QPA_PLATFORM=offscreen PYTHONPATH="work/EVA:work/operator:<依存ディレクトリ>" python -m pytest -q -p no:cacheprovider tests/test_daily_desktop_mascot.py tests/test_daily_aivis.py tests/test_daily_spoken_dialogue.py tests/test_daily_desktop.py tests/test_daily_character_startup.py tests/test_daily_browser_web.py tests/test_daily_integration.py
```
ログは evidence/desktop-replyfix/pytest.log。PySocksは任意の依存で、この試験ではSOCKSを使っていません。
