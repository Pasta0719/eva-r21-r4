"""Data and persistence shared by the independent growth tools."""
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODEL = "qwen4-35b-a3b"
SPEC_SHA = "cb45cef5ac2f3a3bdbd7fe0b80ef92263430a29dc74ae3d15ea61622a7b32bbc"
GROWTH_FORMAT = "eva-r21-autonomous-growth/2"
SEARCH_BUDGET = 40
FINALISTS = 4
MAX_REQUEST = 114688
MAX_RESPONSE = 1048576
MAX_CONTEXT = 8192
MAX_TOKENS = 6144
TIMEOUT = 240
PHASES = ("A", "B", "C")


def stamp():
    return datetime.now(timezone.utc).isoformat()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def encode(data):
    return json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def read(path):
    return json.loads(path.read_bytes())


def atomic(path, data):
    temporary = path.with_name(path.name + ".new")
    with temporary.open("wb") as stream:
        stream.write(encode(data) + b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)
    if os.name == "posix":
        fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def files(root):
    return {p.relative_to(root).as_posix(): file_sha(p) for p in sorted(root.rglob("*"))
            if p.is_file() and not any(part in {"__pycache__", ".pytest_cache"} for part in p.parts)}


def implementation(root=ROOT):
    items = {}
    for name in ("work/EVA/eva", "work/growth"):
        items.update({name + "/" + key: value for key, value in files(root / name).items()})
    if not items or file_sha(root / "MASTER_SPEC.md") != SPEC_SHA:
        raise ValueError("master_spec_or_source_mismatch")
    return items


def append_line(stream, value):
    stream.write(encode(value) + b"\n")
    stream.flush()
    os.fsync(stream.fileno())
