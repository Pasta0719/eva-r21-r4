# R4 PublisherTrial Pacing 修正
Windowsの実行は preflight_stopped / WebStopped / web_robots_pacing。robots.txt の取得と適用までは動作し、待ち時間指定を旧ランチャーが処理できず本文を要求する前に停止。実35Bと独立評価は未実施。R4_RETAINED_DB_SHA256_UNCHANGED は確認済み。
変更・無変更・影響範囲: この固定公開URLの試験だけ、robots.txt で閲覧可能な場合に限り、宣言された最大間隔を待ってから本文を1回要求する。Request-rateの最大窓全体を待つ。3分を超える指定や未対応書式では停止。通常の公開検索の既定動作、DNS保護・閲覧拒否・HTTP 403/429・CAPTCHA・リダイレクトの拒否、本文の確認、推論・引用・独立評価の条件は維持。自動再試行なし。元個体、LAMQ、Test01に書かない。
クラウド回帰58件合格、任意のSOCKS警告1件。模擬応答で待機してから一回だけ取得、閲覧不可・長すぎる間隔・書式不明・許可取消・HTTP拒否では停止を確認。実出版社への接続はクラウドのDNSで停止したため、実本文取得は未確認。Windows側の同一条件を一回のみ試し、拒否が出たらそのまま結果を記録する。
ログ: publisher_pacing_wait は待機予告、body_excerpt_ingested は本文取得・取込み、pending_independent_material は同じ原文に結び付く学習対象の提案（独立評価・採用ではない）。新しいプロファイルのDBは後で照合するため、削除せずに残す。研究資料を採点資料として流用しない。
