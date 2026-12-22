# Linuxでの結果
- 診断版ベース70件合格、修正版の同一70件合格（試験群内にDaily起動・独立評価素材受理・採用・再起動を含む）。3個の既存モック実装のみ、旧JSONから新しい原文片IDの返却に追随。合格条件と既存assertは維持。
- 新規9件合格。模擬HTTPと実SQLiteによる通常・予算分割の通過/未知ID/棄権、主と比較引用、未送信・出典変更の拒否、停止済みDBの読取り専用複製を確認。分割テストは分割条件を与え、その後の選択・完了を実HTTP経路の模擬で確認。
- 元の引用バインダー、検索評価、予算、学習・採用、オペレーターのソースは診断版と同一。学習準備・再開ゲートがASTレベルで一致。
- ベース最初の回は画面のないLinuxでQtが起動できず中断。両版とも QT_QPA_PLATFORM=offscreen で同条件実行。比較試験の初回は模擬receiptの検索語を正規化しておらず失敗。正規化済み記録に修正して再実行。実Windows・実35Bの修正版判定はまだ行っていない。
- 回帰: D=依存モジュールのパス QT_QPA_PLATFORM=offscreen bash evidence/r4-citation-selection/run-regression.sh 展開先。追加機構: 同じPYTHONPATHで tests/test_r4_citation_selection.py を実行。
