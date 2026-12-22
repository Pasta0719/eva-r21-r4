"""Run explicitly selected EVA fixture tests and retain reproducible evidence."""

import argparse
import hashlib
from importlib.metadata import distributions
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from datetime import datetime, timezone


FOCUSED = {
    "work/EVA/eva/app.py": (
        "tests/test_ordinary_fault_repair.py",
        "reference-tests/parent/test_resource_recovery.py",
        "reference-tests/parent/test_cognition_session.py",
        "reference-tests/parent/test_public_research_connection.py",
    ),
    "work/EVA/eva/memory/": (
        "reference-tests/parent/test_cognition.py",
        "reference-tests/parent/test_sync_restore_lineage.py",
        "reference-tests/parent/test_operations.py",
    ),
    "work/EVA/eva/distributed/": (
        "reference-tests/parent/test_sync_restore_lineage.py",
        "reference-tests/parent/test_operations.py",
    ),
    "work/EVA/eva/dsl.py": (
        "reference-tests/parent/test_evolution.py",
        "reference-tests/parent/test_method_inheritance.py",
    ),
    "work/EVA/eva/evolution/": (
        "reference-tests/parent/test_evolution.py",
        "reference-tests/parent/test_method_inheritance.py",
        "reference-tests/parent/test_experience_learning.py",
    ),
    "work/EVA/eva/laboratory/": (
        "reference-tests/parent/test_evolution.py",
        "reference-tests/parent/test_operations.py",
    ),
    "work/EVA/eva/cognition/session.py": (
        "reference-tests/parent/test_cognition_session.py",
        "tests/test_autonomous_growth.py",
    ),
    "work/growth/": ("tests/test_autonomous_growth.py",),
}

INPUTS = ("work/EVA", "work/operator", "work/growth", "tests", "reference-tests", "formal-reassessment")
SPEC = "MASTER_SPEC.md"


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def git(tree, *args):
    return subprocess.check_output(["git", "-C", str(tree), *args], encoding="utf-8").strip()


def changed_tests(tree, base):
    changed = git(tree, "diff", "--name-only", "--no-renames", base, "--").splitlines()
    changed += git(tree, "ls-files", "--others", "--exclude-standard", "--", *INPUTS).splitlines()
    selected = set()
    unknown = []
    for name in changed:
        if name.startswith(("tests/test_", "reference-tests/parent/test_")) and name.endswith(".py"):
            if (tree / name).is_file():
                selected.add(name)
            continue
        if not name.startswith(("work/EVA/", "work/operator/", "work/growth/")):
            continue
        covered = False
        for prefix, targets in FOCUSED.items():
            if name == prefix or (prefix.endswith("/") and name.startswith(prefix)):
                selected.update(targets)
                covered = True
        if not covered:
            unknown.append(name)
    if unknown:
        raise ValueError("Choose tests explicitly for unmapped changes: " + ", ".join(unknown))
    return sorted(selected)


def inputs(tree, extra):
    paths = {tree / SPEC, *(tree / case.partition("::")[0] for case in extra)}
    paths.update(tree.glob("work/requirements-*"))
    for name in INPUTS:
        paths.update(path for path in (tree / name).rglob("*") if path.is_file()
                     and not any(part in {"__pycache__", ".pytest_cache", ".git"} for part in path.parts))
    return {path.relative_to(tree).as_posix(): sha(path) for path in sorted(paths)}


def pytest_worker(output, tree, args):
    import pytest
    import eva

    expected = tree / "work/EVA/eva/__init__.py"
    if Path(eva.__file__).resolve() != expected:
        raise RuntimeError(f"EVA import is outside the selected tree: {eva.__file__}")

    with output.open("w", encoding="utf-8", buffering=1) as stream:
        def record(**data):
            stream.write(json.dumps(data, ensure_ascii=False) + "\n")

        class Reports:
            def pytest_collection_finish(self, session):
                for item in session.items:
                    record(event="selected", nodeid=item.nodeid)

            def pytest_deselected(self, items):
                for item in items:
                    record(event="deselected", nodeid=item.nodeid)

            def pytest_collectreport(self, report):
                if not report.passed:
                    record(event="collection", nodeid=report.nodeid, outcome=report.outcome)

            def pytest_runtest_logreport(self, report):
                record(event="test", nodeid=report.nodeid, phase=report.when, outcome=report.outcome,
                       xfail=getattr(report, "wasxfail", None))

        return pytest.main(args, plugins=[Reports()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tree", required=True, type=Path)
    parser.add_argument("--deps", required=True, type=Path, help="Read-only site-packages directory")
    parser.add_argument("--out", required=True, type=Path, help="Fresh directory outside the source tree")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--changed-from", metavar="REF")
    selection.add_argument("--test", action="append", metavar="PATH[::TEST]")
    parser.add_argument("--boundary", required=True, help="Native mechanisms and replaced dependencies")
    args = parser.parse_args()
    tree, deps, out = (path.resolve() for path in (args.tree, args.deps, args.out))
    try:
        if out.is_relative_to(tree):
            raise ValueError("Evidence directory must be outside the source tree")
        selected = args.test or changed_tests(tree, args.changed_from)
        if not selected:
            raise ValueError("No tests selected")
        cases = []
        for selector in selected:
            path = (tree / selector.partition("::")[0]).resolve()
            if not path.is_relative_to(tree) or not path.is_file() or path.suffix != ".py":
                raise ValueError(f"Select a Python test file in the source tree: {selector}")
            cases.append(path.relative_to(tree).as_posix() + selector[len(selector.partition("::")[0]):])
        before = inputs(tree, cases)
        dependency_versions = {dist.metadata["Name"]: dist.version for dist in distributions(path=[str(deps)])}
        if "pytest" not in dependency_versions:
            raise ValueError("pytest is required in the selected dependency directory")
        out.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    env = {key: value for key, value in os.environ.items() if not key.upper().startswith("EVA_")}
    env.update(PYTHONPATH=os.pathsep.join(str(path) for path in
               (tree / "work/EVA", tree / "work/operator", tree / "reference-tests/parent", deps)),
               # The growth test launches a -I -S worker; it cannot inherit PYTHONPATH.
               EVA_GROWTH_TEST_DEPS=str(deps),
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTEST_ADDOPTS="", PYTEST_PLUGINS="", QT_QPA_PLATFORM="offscreen",
               PYTHONIOENCODING="utf-8", PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-S", "-B", str(Path(__file__).resolve()), "_pytest", str(out / "tests.jsonl"),
               str(tree), "-vv", "-p", "no:cacheprovider", "-m", "not live",
               "--basetemp", str(out / "tmp"), *cases]
    meta = {"started": timestamp(), "source": str(tree), "command": command, "platform": platform.platform(),
            "python": sys.version, "python_sha256": sha(Path(sys.executable)), "dependencies_at": str(deps),
            "dependencies": dict(sorted(dependency_versions.items())), "boundary": args.boundary,
            "execution_scope": "fixture tests, live marker excluded", "changed_from": args.changed_from,
            "runner_sha256": sha(Path(__file__)), "tests": cases, "input_sha256": before}
    write_json(out / "run.json", meta)
    with (out / "stdout.log").open("wb") as stdout, (out / "stderr.log").open("wb") as stderr:
        completed = subprocess.run(command, cwd=tree, env=env, stdout=stdout, stderr=stderr, check=False)
    unchanged = before == inputs(tree, cases)
    meta.update(finished=timestamp(), pytest_exit=completed.returncode, inputs_unchanged=unchanged,
                evidence_complete=(out / "tests.jsonl").is_file() and unchanged)
    write_json(out / "run.json", meta)
    print(f"pytest exit={completed.returncode}, inputs unchanged={unchanged}, evidence={out}")
    return completed.returncode if meta["evidence_complete"] else 1


if __name__ == "__main__":
    if len(sys.argv) > 3 and sys.argv[1] == "_pytest":
        raise SystemExit(pytest_worker(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4:]))
    raise SystemExit(main())
