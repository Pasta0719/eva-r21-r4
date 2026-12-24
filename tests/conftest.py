"""Make `pytest tests` work from a bare checkout.

The suite imports the application from ``work/EVA``, the operator tools
from ``work/operator`` and shared fixtures from ``reference-tests/parent``
and ``test-support``.  Previously every runner had to hand-assemble
PYTHONPATH; forgetting one entry turned into collection errors and, worse,
subprocess fixtures failing with ModuleNotFoundError deep inside a test.
Seed both ``sys.path`` (this process) and ``PYTHONPATH`` (subprocesses the
tests spawn) here so the layout is stated once.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_PATHS = [
    ROOT / "work" / "EVA",
    ROOT / "work" / "operator",
    ROOT / "tests",
    ROOT / "evaluator",
    ROOT / "reference-tests" / "parent",
    ROOT / "test-support",
]

for _path in reversed(_PATHS):
    if _path.is_dir() and str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

_existing = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
_merged = [str(p) for p in _PATHS if p.is_dir()]
for _path in _existing:
    if _path not in _merged:
        _merged.append(_path)
os.environ["PYTHONPATH"] = os.pathsep.join(_merged)

# The suite's private-material checks reject group/other-writable files.
# Runners with a permissive umask (e.g. 0007 in some containers) would
# otherwise fail dozens of fixtures that write plain files; pin the
# conventional umask the fixtures were written against.
os.umask(0o022)
