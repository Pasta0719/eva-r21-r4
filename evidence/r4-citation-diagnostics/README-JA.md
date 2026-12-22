# 検証結果
- Linux/Python 3.12。元R4の同じ既存回帰24件が合格。診断版では同じ24件に専用2件を加え、26件合格。
- 専用試験は実SQLite・通常認知・模擬HTTPモデルを利用し、ログ有効／無効／書込不能の3条件で同一入力の結合・拒否・検索判定が変化しないこと、通常の送信パケットの出典IDとログIDが一致することを確認。送信前拒否・分割段階・再試行の帰属はメタデータ単体試験。
- 両ログのPySocks警告は同じ任意依存の警告。Windows実行、実35B再現、正式な採用試験は未実施。
- 実行例（Linux、依存導入済みPython、ZIP展開ルート）:
  `PYTHONPATH="$PWD/work/EVA:$PWD/work/operator:$PWD/reference-tests/parent" python -B -m pytest -q -p no:cacheprovider tests/test_r4_citation_diagnostics.py reference-tests/parent/test_session_search_dispatch.py reference-tests/parent/test_real_lamq_diagnostic.py reference-tests/parent/test_cognition_session.py tests/test_design_budget_fallback.py`
  元R4では上記から `tests/test_r4_citation_diagnostics.py` を外した。
