"""Same import layout as tests/conftest.py, for the qa suite."""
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
os.umask(0o022)
