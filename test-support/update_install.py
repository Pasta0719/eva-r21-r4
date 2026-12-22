"""Update source and documentation while preserving the existing application data."""
from __future__ import annotations

import argparse
import os
import shutil
import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

from PySide6.QtCore import QLockFile


def check_existing_individual(database: Path):
    """Fail closed instead of upgrading into an empty or incorrect data folder."""
    import hashlib
    import json

    if not database.is_file():
        raise ValueError("既存の eva.db が見つかりません。EVA のデータフォルダーを確認してください。")
    with closing(sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        row = db.execute("""SELECT i.id,i.current_genome,g.body FROM identity i
                            LEFT JOIN genomes g ON g.id=i.current_genome WHERE i.singleton=1""").fetchone()
        if not row or not row[0] or not row[1] or not row[2]:
            raise ValueError("既存個体または現行DNAの記録を確認できないため、更新を中止しました。")
        genome = json.loads(row[2])
        if not isinstance(genome, dict):
            raise ValueError("現行DNAの形式を確認できないため、更新を中止しました。")
        recorded = genome.pop("genome_id", None)
        canonical = json.dumps(genome, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        if (recorded != row[1] or hashlib.sha256(canonical.encode()).hexdigest() != recorded
                or type(genome.get("generation")) is not int or genome["generation"] < 1):
            raise ValueError("現行DNAの整合性を確認できないため、更新を中止しました。")
        return {"eva_id": row[0], "genome_id": recorded, "generation": genome["generation"]}


def update(source: Path, install: Path, data: Path, *, require_existing_db=False):
    if source == install or not all((install / name).is_file() for name in ("Start.bat", "pyproject.toml")):
        raise ValueError("既存EVAのアプリフォルダーを指定してください。")
    if not data.is_dir():
        raise ValueError("既存のデータフォルダーを指定してください。")
    lock = QLockFile(str(data / "eva.lock"))
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        raise RuntimeError("EVAを正常終了してから更新してください。")
    try:
        database = data / "eva.db"
        if require_existing_db:
            check_existing_individual(database)
        documents = ["README.md", "TEST_RESULTS.md", "WINDOWS-TEST.md", "LAMQ-WINDOWS.md", "pyproject.toml", "Start.bat", "Setup.ps1",
                     "Update.ps1", "update_install.py"]
        # Older release sources may not have this preview-specific guide.
        documents = [name for name in documents if name not in {"WINDOWS-TEST.md", "LAMQ-WINDOWS.md"} or (source / name).is_file()]
        documents += [name for name in ("Export-EVA-Dialogue-Trace.py", "Probe-EVA-LAMQ.py", "LAMQ35-DIALOGUE.md", "LAMQ35-LIMIT.md", "LAMQ35-BUDGET.md", "LAMQ35-OBSERVATION.md", "OBSERVATION-REVIEW.md",
                      "LAMQ35-INQUIRY.md", "LAMQ35-INQUIRY-RESULTS.md", "EXPERIENCE-LEARNING.md", "EXPERIENCE-RESULTS.md",
                      "EXPERIENCE-REGRESSION.txt", "EXPERIENCE-REFERENCES.md", "EXPERIENCE-REFERENCES-RESULTS.md",
                      "EXPERIENCE-REFERENCES-REGRESSION.txt", "AUTONOMOUS-ACTIVITY.md",
                      "AUTONOMOUS-ACTIVITY-RESULTS.md", "AUTONOMOUS-ACTIVITY-REGRESSION.txt",
                      "COGNITION-LOOP-AUDIT.md", "COGNITION-LOOP-WINDOWS.md", "COGNITION-LOOP-REGRESSION.txt", "INQUIRY-RESOLUTION-AUDIT.md", "INQUIRY-RESOLUTION-WINDOWS.md",
                      "INQUIRY-RESOLUTION-REGRESSION.txt", "INQUIRY-FOLLOWTHROUGH-AUDIT.md", "INQUIRY-FOLLOWTHROUGH-WINDOWS.md",
                      "INQUIRY-FOLLOWTHROUGH-REGRESSION.txt", "INQUIRY-BUDGET-AUDIT.md", "INQUIRY-BUDGET-WINDOWS.md",
                      "INQUIRY-BUDGET-REGRESSION.txt", "INQUIRY-PHASES-AUDIT.md", "INQUIRY-PHASES-WINDOWS.md",
                      "INQUIRY-PHASES-REGRESSION.txt", "COGNITIVE-CENTER-AUDIT.md", "COGNITIVE-CENTER-WINDOWS.md",
                      "COGNITIVE-CENTER-REGRESSION.txt", "LAMQ35-BUILD-ID.txt", "LAMQ35-REGRESSION.txt", "WIN-TRACE-LAMQ35.cmd",
                      "EVA-COGNITION-DIAG.py", "WIN-COGNITION-DIAG.cmd", "COGNITION-SESSION-AUDIT.md",
                      "COGNITION-SESSION-WINDOWS.md", "COGNITION-SESSION-REGRESSION.txt",
                      "MASTER-SPEC-CONFORMANCE.md", "SPEC-CONFORMANCE-REGRESSION.txt", "MASTER_SPEC.md",
                      "REAL-LAMQ-DIAGNOSTIC-AUDIT.md", "REAL-LAMQ-REGRESSION.txt",
                      "ATTACHMENT-FOLLOWTHROUGH-AUDIT.md", "ATTACHMENT-FOLLOWTHROUGH-REGRESSION.txt",
                      "SESSION-SEARCH-AUDIT.md", "SESSION-SEARCH-REGRESSION.txt",
                      "CONTEXT-LEARNING-AUDIT.md", "CONTEXT-LEARNING-REGRESSION.txt",
                      "RESOURCE-RECOVERY-AUDIT.md", "RESOURCE-RECOVERY-REGRESSION.txt",
                      "DIALOGUE-COGNITION-AUDIT.md", "DIALOGUE-COGNITION-REGRESSION.txt",
                      "CORE-GROUNDING-AUDIT.md", "CORE-GROUNDING-REGRESSION.txt",
                      "UNIFIED-COGNITION-AUDIT.md", "UNIFIED-COGNITION-REGRESSION.txt", "UNIFIED-COGNITION-WINDOWS.md", "CLOUD-IMPLEMENTATION-GATE.md")
                      if (source / name).is_file()]
        sources = [source / name for name in documents]
        sources += sorted((source / "eva").rglob("*.py"))
        sources += sorted((source / "tests").glob("test_*.py"))
        for name in ("eva_lamq_trace_counters.json", "eva_lamq_attachment_trace_counters.json", "eva_gui_search_trace_counters.json"):
            if (fixture := source / "tests" / name).is_file():
                sources.append(fixture)
        source_audit = source / "audit"
        for name in ("windows_identity.py", "soak.py", "release_gate.py",
                     "CP03-FROZEN-CASES.json", "CP03-TRANSFER-FIXTURE.json"):
            if (source_audit / name).is_file():
                sources.append(source_audit / name)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        backup = (install / "_update_backups" / stamp).resolve()
        if not backup.is_relative_to(install):
            raise ValueError("バックアップ先がインストールフォルダーの外にあります。")
        backup.mkdir(parents=True, exist_ok=False)
        if database.is_file():
            with closing(sqlite3.connect(database.as_uri() + "?mode=ro", uri=True)) as origin, \
                    closing(sqlite3.connect(backup / "eva.db")) as snapshot:
                origin.backup(snapshot)
                if snapshot.execute("PRAGMA quick_check").fetchone()[0] != "ok":
                    raise RuntimeError("更新前データベースのバックアップを検証できませんでした。")
        changes = []
        for src in sources:
            relative = src.relative_to(source)
            target = install / relative
            if not target.resolve().is_relative_to(install):
                raise ValueError(f"更新対象が外部を参照しています。 {relative}")
            old = backup / "files" / relative if target.is_file() else None
            if old:
                old.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(target, old)
            incoming = backup / "incoming" / relative
            incoming.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, incoming)
            changes.append((target, old, incoming))
        applied = []
        try:
            for target, old, incoming in changes:
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(incoming, target)
                applied.append((target, old, incoming))
        except OSError:
            for target, old, incoming in reversed(applied):
                if old:
                    shutil.copy2(old, incoming)
                    os.replace(incoming, target)
                else:
                    target.unlink(missing_ok=True)
            raise
        return backup
    finally:
        lock.unlock()


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("install", type=Path)
    cli.add_argument("--data-dir", type=Path, default=Path(os.environ.get("EVA_DATA_DIR", "data")))
    cli.add_argument("--require-existing-db", action="store_true")
    options = cli.parse_args()
    install = options.install.resolve()
    try:
        location = update(Path(__file__).resolve().parent, install, (install / options.data_dir).resolve(),
                          require_existing_db=options.require_existing_db)
    except (ValueError, OSError, RuntimeError, sqlite3.Error) as error:
        cli.exit(1, f"{error}\n")
    print(f"更新を完了しました。\n更新前バックアップ {location}\n既存フォルダーの Start.bat で起動できます。")
