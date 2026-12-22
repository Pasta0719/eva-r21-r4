# EVA Daily 専用ブラウザ試験版

既存の環境に上書きしない。Windows Edge の通常プロファイル、既存 EVA、
LAMQ、Test01、評価用の秘密鍵・資料を開かずに試す。

## 何が試せるか

- `work/EVA/Check-WebBrowser.py`: Windows に既にある Edge を一時プロファイル
  で起動し、合成検索ページから公開 HTTPS リンクだけを選ぶ。続いて合成ページの
  タイトル・本文を読む。合格マーカーは `EVA_WEB_BROWSER_FIXTURE_OK`。
- 同じコマンドに `--live` を加えると、実際の公開サイト IANA の資料を
  1ページだけ取得して本文を読む。合格は `EVA_WEB_PUBLIC_PAGE_OK`。
  これは実検索・EVAの自律判断・採用・成長の合格ではない。
- `--frontend https://wiby.me/ --query "ocean circulation"` で Wiby の公開 HTML 検索ページを使用する。
  `--live` なしでは、前回合格した合成・IANA試験を繰り返さない。
  検索結果から別サイトの本文まで取得すれば `EVA_WEB_SEARCH_PAGE_OK`。
  Wibyは古い軽量サイトが中心の小さな検索エンジンで、検索語によっては対象がない。
  自動取得を許可された SearXNG の公開 HTTPS `/search` も従来通り使える。
  いずれも検索 API・API キーは使用しない。
- 通常 Daily につなぐ場合は、既存個体とは別の新しいプロファイルで
  `Start-Daily.ps1 -PublicResearch -PublicProvider Crossref,Web -WebFrontend <承認済みURL>`。
  Daily用の依存関係とオプション `.[web-browser]` が必要。検索語は検索ワーカーが
  取得済み公開タイトルから選ぶ。私的な会話、ローカル資料、独立評価からは作らない。
  Web不許可時や、未設定時に既定動作は変わらない。実35B試験や本番利用はまだ行わない。

## 取得する内容

専用 Chromium/Edge はページの静的な本文を抽出する。外部への HTTP GET は
  別の取得処理だけが行い、ブラウザにはネットワークを渡さない。
  公開 HTTPS、DNSで事前検証したIPへの接続、ホスト名のTLS検証、robots.txt、
  本文サイズ、対象サイト数、取り消しを確認する。リダイレクト、ログイン、
  CAPTCHA回避、ローカルIP、ファイル、フォーム、サイトのJavaScriptは対象外。
  JavaScriptがないと本文が出ないサイトは読めない。評価方式は未変更。

## 合格と未確認

クラウドの自動試験は模擬ブラウザ・模擬通信を使用。Linuxでの専用Chromiumの
  取得は403で拒否され、実ブラウザ起動のスモークは未合格。
  その理由でWindows Edge試験を分離した。テストログは evidence/ に収録。

## Wiby 追加版の実行証跡

- 既存ZIPのWindows Edge検証結果: 合成検索画面 PASS / IANA実ページ PASS (776文字)。
- Wibyの公式OpenSearch定義でHTMLの検索URLを確認。robots.txtはHTTP 200で検索ルートは一般ルールの拒否対象外。
- Wiby検索HTMLを一度取得し、製品の静的HTML処理で公開HTTPSの候補リンク8件を確認。
- 差分回帰25件合格。通常の研究レーンへの取り込みは模擬ブラウザ・模擬通信で確認。
- クラウドでは製品の直結DNSとサンドボックス付きChromium起動が成立しなかった。
  Wiby検索→結果本文の専用Edgeによる通しはWindowsでの確認対象。
- 実35Bでの自律判断・能力採用・成長をこの試験の成果として扱わない。
