# 統合版の作業再開

対象は `work/r21-daily-merged`。照合情報は `INTEGRATED-RESULTS-JA.md` とGitに保存しています。統合基準コミットは `f83afc1ed48047d71a769e87745456b171dd26b3`、製品ソースの確定コミットは `8d0c91676b660c83ae1e75e2e8638762476a0e8b` です。前回の独立監査修正版は別の `outputs/EVA-R21-Daily-Fix.zip` として保存済みです。

生ログは `work/daily-merged-evidence` に保存しています。ユーザーが受領した四つの元ZIP、既存EVA、LAMQ、Test01、旧実験証拠には書き込んでいません。最終ZIPへ作業プロファイル・SQLite DB・鍵は入れません。

## 再開時の確認

1. `notice-before.json` と `notice-after.json` に普通のQt起動からの研究通知・別活動・通常チャットの結果があるか確認。
2. `release-unified/run.json` の終了コード、選択した試験、入力ハッシュを確認。旧Cの評価は封印時版のまま維持。
3. 最終ソースの実機GUIは `gui-unified.json`、起動スクリプトは `native-entrypoint.*`、専用Edgeと公開調査は `browser-live` と `browser-daily-live`。音声は `sapi-interrupt-final` と `audio-roundtrip`。
4. `meta-reviewed-positive.stdout.log`、`meta-reviewed-tie.stdout.log` と旧ラボの `meta-lab-run` を区別して確認。実モデル・実資料から本番の変更を獲得した証拠は未収録。採用条件は緩めない。

```powershell
$deps='C:\Users\EVA_USER\Documents\Codex\2026-12-16\new-chat\work\eva-venv\Lib\site-packages'
python -B work/r21-daily-merged/verify_eva.py --tree work/r21-daily-merged --deps $deps `
  --out work/daily-merged-evidence/next `
  --test tests/test_daily_integration.py --test tests/test_daily_browser_web.py `
  --test tests/test_daily_character_startup.py --test tests/test_daily_audit_fixes.py `
  --boundary 'Windows native Qt and SQLite; fixture model and public/evaluation inputs'
```

確定版のZIPは作業ディレクトリから `python -B work/package_daily_merged.py --release --run release-unified` で再作成できます。既存の結果は証拠のため残し、再試験の出力先には新しいディレクトリ名を指定します。
