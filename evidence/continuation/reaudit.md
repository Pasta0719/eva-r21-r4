# 独立再監査・work/next の開発途中スナップショット

実装者とは別担当で、同一環境のソースを読取専用で照合。実機試験、秘密鍵確認、独立評価の発行は行っていない。前回指摘に対する静的再判定であり、以後の修正は別途確認を要する。

|対象|判定|根拠と残る検証|
|---|---|---|
|判定取込|静的に解消|learning/daily_profile_lease.py 120 は pending_evaluation をSQLで先に絞り、LIMIT -1 で全件を取得。上限48の取りこぼしを解消。全件メモリ展開負荷と、先に採用した後の古い親世代の拒否は別途試験。|
|A/Bテキスト経路|静的に解消|intelligence/router.py 54、99 で4種の活動の明示指定より構成を優先し、チャット候補を単独IDに制約。embedの経路は依然専用設定なし。|
|Windows改行|限定的対応|perception/documents.py 90付近は均一CRLFのtxtだけをLFに変換し、元の長さ、改行形式、原バイトハッシュを残す。example_manifest.py 38付近はWindows二重変換の均一CSVを完全行のときだけ復元。混在・複数行引用・旧索引と新索引の併用は原本対照が必要。|
|経験転用|部分接続|cognition/session.py 2506、2636、2865 → transfer_hint.remember → daily_training_nomination.py 176、181 で合成順へ到達。提示ID、継承能力、親世代、入出力型を検査。利用順の変更は貢献を保証しない。実際に提示された能力と経験をモデルが引用し、対照で探索回数または未見出力が改善したかは別判定。|
|保護訓練供給|部分接続|work/operator/daily_training_supply.py は別の審査鍵で署名された要求別の review.json を必要とし、訓練のみ署名して渡す。reviewed_material の照合、分割の重複、露出一覧、台帳の再利用制限を確認。適用は単一ASCII入力の一部。署名済み審査資料の新規取得、保護評価側へ同一資料を独立予約して返却する一貫処理、未認可の任意課題に対する自動評価は未立証。|

## 修正推奨
- 監査時の daily_training_nomination._publish は record 全体を公開する。新設の ordinary_training.transfer_hint が含む経験ID、仮説ダイジェスト、モデル識別子を既存の評価用出力に広げないよう、ローカル記録と公開側を分離する。候補と承認内容の結合、訓練記録の検査は維持する。
- daily_training_supply.supply で既発行分は元の署名本体を再使用するため、3600秒を経過すると decode が失効扱いにする。自動再署名を行わず、期限切れと再審査の必要性を明示する。審査が存在しない依頼は保留する。
- daily_material_author.prepare は要求の state と policy、研究出典の一致を要求する。既存の daily_evaluation_supply は保護依頼を除外する。新しい保護依頼が審査できる形式で評価者に届くまでの接続を別途試験する。

総合判定は一部改善・全体保留。保護された独立判定が不要になったことを示す根拠はない。
