"""Evaluator-only retention archive; it is never copied with a learner DB."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sqlite3
import stat

from eva.kernel import canonical


def _guard(path):
    raw = path.lstat()
    if (raw.st_uid != os.geteuid() or raw.st_nlink != 1 or not stat.S_ISREG(raw.st_mode) or raw.st_mode & 0o077):
        raise PermissionError("daily_retention_vault_file")
    return raw.st_dev, raw.st_ino


class Vault:
    def __init__(self, root, *, create=False):
        self.root = Path(root)
        info = self.root.lstat()
        if (not self.root.is_absolute() or self.root.resolve() != self.root
                or not stat.S_ISDIR(info.st_mode) or info.st_uid != os.geteuid()
                or os.getuid() != os.geteuid() or os.getuid() == 0 or info.st_mode & 0o077):
            raise PermissionError("daily_retention_vault_directory")
        self.root_pin = info.st_dev, info.st_ino
        self.path = self.root / "daily-retention.sqlite"
        if create:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            os.close(fd)
        self.pin = _guard(self.path)
        if create:
            with self._open(write=True) as db:
                db.execute("CREATE TABLE retention (ref TEXT PRIMARY KEY, body TEXT NOT NULL)")

    @contextmanager
    def _open(self, *, write=False):
        info = self.root.lstat()
        if (info.st_uid != os.geteuid() or not stat.S_ISDIR(info.st_mode) or info.st_mode & 0o077
                or (info.st_dev, info.st_ino) != self.root_pin or _guard(self.path) != self.pin):
            raise PermissionError("daily_retention_vault_changed")
        db = sqlite3.connect(self.path.as_uri() + ("?mode=rw" if write else "?mode=ro"), uri=True)
        try:
            if not write:
                db.execute("PRAGMA query_only=ON")
            with db:
                yield db
        finally:
            db.close()

    def put(self, ref, row):
        with self._open(write=True) as db:
            db.execute("BEGIN IMMEDIATE")
            prior = db.execute("SELECT body FROM retention WHERE ref=?", (ref,)).fetchone()
            payload = canonical(row)
            if prior and prior[0] != payload:
                raise PermissionError("daily_retention_conflicting_proof")
            if prior is None:
                db.execute("INSERT INTO retention VALUES (?,?)", (ref, payload))

    def get(self, ref):
        with self._open() as db:
            row = db.execute("SELECT body FROM retention WHERE ref=?", (ref,)).fetchone()
            return json.loads(row[0]) if row else None
