"""EVA watch: ledger conservation audit. Always prints one conclusion.

Usage:
    python Watch-Ledger.py <profile-dir> [--json]

Exit code 0 only when the conclusion is 動いている or 仕事がない.
The audit self-tests on known-answer synthetic data before reading the
real DB; if the ruler is broken the conclusion says so and no claim
about EVA is made.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from eva.work_ledger import audit_with_self_test


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", help="profile directory containing eva.db")
    parser.add_argument("--json", action="store_true", help="print full JSON")
    args = parser.parse_args()
    profile = Path(args.profile)
    result = audit_with_self_test(
        profile / "eva.db", status_path=profile / "daily-status.json")
    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=1, default=str))
    else:
        print(f"結論: {result['conclusion']}")
        print(f"理由: {result['reason']}")
        print(f"確認時刻: {result.get('at')}")
        if "total_rows" in result:
            print(f"全行数: {result['total_rows']}  台帳: {result['ledger']}")
            print(f"開閉内訳: {result['dispositions']}")
            print(f"期限超過: {result['overdue_count']}件 {result['overdue_by_circuit']}")
            for item in result["overdue_oldest"][:5]:
                print(f"  最古級: {item['circuit']} {item['row_id']} "
                      f"期限{item['deadline_at']} 超過{item['overdue_hours']}時間")
            print(f"直近60分失敗: {result['recent_failures_60m']}")
            print(f"複合候補提示: {result.get('candidate_presentation')}")
            print(f"待ちプール: {result.get('pools')}")
            print(f"学習候補プール: {result.get('signal_pool')}")
            print(f"未知の状態値: {result['unknown_states']}")
            print(f"状態ファイル: {result.get('status_file')}")
    return 0 if result["conclusion"] in ("動いている", "仕事がない") else 2


if __name__ == "__main__":
    raise SystemExit(main())
