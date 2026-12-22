"""Operator-side reference ledger; never share its database with EVA.

This provides atomic consumption and restart persistence, not rollback
resistance against the operator or a party with filesystem access.
Call only after independently verifying the signed comparison manifest.
"""
from hashlib import sha256
import re
import sqlite3
from contextlib import closing

_FIELDS = re.compile(r"[0-9a-f]{64}")
_SCHEMA = """CREATE TABLE claims (
    nonce TEXT PRIMARY KEY NOT NULL,
    request TEXT UNIQUE NOT NULL,
    manifest TEXT NOT NULL,
    authority TEXT NOT NULL,
    state TEXT NOT NULL CHECK(state IN ('pending','claimed','revoked'))
)"""


def _check(*fields):
    if not all(type(x) is str and _FIELDS.fullmatch(x) for x in fields):
        raise ValueError("invalid_digest")


class Ledger:
    def __init__(self, existing_path, *, sealed_read_only=False):
        # Never create a ledger on restart. Historical reads use a stopped,
        # immutable mount and must refuse data dependent on a SQLite sidecar.
        import os
        from pathlib import Path
        path = Path(existing_path)
        if type(sealed_read_only) is not bool or sealed_read_only and any(
                os.path.lexists(str(path)+suffix) for suffix in ("-wal","-shm","-journal",".recovery-required")):
            raise PermissionError("preview_historical_ledger_unsealed")
        self._uri = path.resolve().as_uri() + ("?mode=ro&immutable=1" if sealed_read_only else "?mode=rw")

    @classmethod
    def provision(cls, new_path):
        # Separate explicit operator step; never provision during client startup.
        import os
        fd = os.open(new_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
        os.close(fd)
        result = cls(new_path)
        with closing(result._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute(_SCHEMA)
            db.execute("CREATE TABLE revoked (authority TEXT PRIMARY KEY NOT NULL)")
            db.execute("CREATE TABLE measurements (nonce TEXT PRIMARY KEY NOT NULL)")
            db.execute("""CREATE TABLE nonadoptions (
                nonce TEXT PRIMARY KEY NOT NULL, qualification TEXT NOT NULL,
                observation TEXT NOT NULL, decision TEXT NOT NULL)""")
            db.execute("""CREATE TABLE continuations (
                nonce TEXT PRIMARY KEY NOT NULL, slot TEXT UNIQUE NOT NULL)""")
            db.execute("""CREATE TABLE issued (
                nonce TEXT PRIMARY KEY NOT NULL, binding TEXT NOT NULL,
                raw BLOB NOT NULL, signature BLOB NOT NULL, native_projection BLOB)""")
        return result

    def _connect(self):
        return sqlite3.connect(self._uri, uri=True, timeout=5)

    def register(self, nonce, request, manifest, authority):
        _check(nonce, request, manifest, authority)
        with closing(self._connect()) as db, db:
            return db.execute(
                "INSERT INTO claims SELECT ?, ?, ?, ?, 'pending' "
                "WHERE NOT EXISTS (SELECT 1 FROM revoked WHERE authority=?) "
                "ON CONFLICT DO NOTHING", (nonce, request, manifest, authority, authority)
            ).rowcount == 1

    def claim(self, nonce, request, manifest, authority):
        _check(nonce, request, manifest, authority)
        with closing(self._connect()) as db, db:
            if db.execute(
                "UPDATE claims SET state='claimed' "
                "WHERE nonce=? AND request=? AND manifest=? AND authority=? AND state='pending'",
                (nonce, request, manifest, authority)
            ).rowcount == 1:
                return (nonce, request, manifest, authority)
        return None

    def begin_measurement(self, nonce, request, manifest, authority):
        """Spend the evaluation once, after the existing admission claim."""
        _check(nonce, request, manifest, authority)
        with closing(self._connect()) as db, db:
            return db.execute(
                "INSERT INTO measurements SELECT nonce FROM claims "
                "WHERE nonce=? AND request=? AND manifest=? AND authority=? AND state='claimed' "
                "ON CONFLICT DO NOTHING", (nonce, request, manifest, authority)
            ).rowcount == 1

    def current(self, nonce, request, manifest, authority):
        _check(nonce, request, manifest, authority)
        with closing(self._connect()) as db:
            return db.execute(
                "SELECT nonce, request, manifest, authority FROM claims "
                "WHERE nonce=? AND request=? AND manifest=? AND authority=? AND state='claimed'",
                (nonce, request, manifest, authority)
            ).fetchone()

    def revoke_authority(self, authority):
        _check(authority)
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("INSERT INTO revoked VALUES (?) ON CONFLICT DO NOTHING", (authority,))
            db.execute("UPDATE claims SET state='revoked' WHERE authority=?", (authority,))

    def complete_without_issuance(self, coordinates, *, qualification, observation, decision):
        """Fence an exact spent claim after the protected evaluator confirms nonadoption.

        Never accept profile/model findings or call on worker startup. A missing
        completion (including a crash between the stores) cannot advance a trial.
        Receipts already issued for this claim prevent changing its disposition.
        """
        _check(*coordinates, qualification, observation, decision)
        if len(coordinates) != 4:
            raise ValueError("invalid_coordinates")
        nonce=coordinates[0]
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute(
                "SELECT 1 FROM claims JOIN measurements USING (nonce) "
                "WHERE nonce=? AND request=? AND manifest=? AND authority=? AND state='claimed' "
                "AND NOT EXISTS(SELECT 1 FROM issued WHERE nonce=claims.nonce)",coordinates
            ).fetchone():
                return False
            db.execute("INSERT INTO nonadoptions VALUES (?,?,?,?)",(nonce,qualification,observation,decision))
            if db.execute("UPDATE claims SET state='revoked' WHERE nonce=? AND state='claimed'",(nonce,)).rowcount!=1:
                raise RuntimeError("nonadoption_claim_changed")
            return True

    @staticmethod
    def _read_nonadoption(db, coordinates):
        return db.execute(
            "SELECT qualification, observation, decision FROM claims "
            "JOIN nonadoptions USING (nonce) JOIN measurements USING (nonce) "
            "WHERE nonce=? AND request=? AND manifest=? AND authority=? AND state='revoked' "
            "AND NOT EXISTS (SELECT 1 FROM issued WHERE nonce=claims.nonce) "
            "AND NOT EXISTS (SELECT 1 FROM revoked WHERE authority=claims.authority)",
            coordinates).fetchone()

    def read_nonadoption(self, coordinates):
        """Read only an exact operator-bound claim; this is not a grant or receipt."""
        _check(*coordinates)
        if len(coordinates)!=4:
            raise ValueError("invalid_coordinates")
        with closing(self._connect()) as db, db:
            return self._read_nonadoption(db, coordinates)

    @staticmethod
    def _read_reserved_slot(db, nonce, slot):
        return db.execute("SELECT slot FROM continuations WHERE nonce=?", (nonce,)).fetchone() == (slot,)

    def has_continuation(self, coordinates, *, qualification, observation, decision, slot):
        """Read exact nonadoption and reservation together without changing either."""
        expected = (qualification, observation, decision)
        _check(*coordinates, *expected, slot)
        if len(coordinates)!=4:
            raise ValueError("invalid_coordinates")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN")
            return (self._read_nonadoption(db, coordinates) == expected
                    and self._read_reserved_slot(db, coordinates[0], slot))

    def reserve_continuation(self, coordinates, *, qualification, observation, decision, slot):
        """Reserve at most one successor of an independently completed nonadoption.

        An identical retry can resume provisioning the reserved slot. It cannot
        authorize a different slot, issue an outcome, or reopen the old nonce.
        Call only after stopped-profile corroboration; this is not a grant.
        """
        expected = (qualification, observation, decision)
        _check(*coordinates, *expected, slot)
        if len(coordinates)!=4:
            raise ValueError("invalid_coordinates")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if self._read_nonadoption(db, coordinates) != expected:
                return False
            nonce = coordinates[0]
            db.execute("INSERT INTO continuations VALUES (?,?) ON CONFLICT DO NOTHING", (nonce, slot))
            return self._read_reserved_slot(db, nonce, slot)

    def issue_once(self, coordinates, binding, issue, *, native_projection=None):
        """Private operator transaction. Return None for a conflicting projection."""
        from eva.learning.independent_method_outcome_receipt import MAX_RECEIPT_BYTES
        _check(*coordinates, binding)
        if native_projection is not None and (
                type(native_projection) is not bytes or not 1 <= len(native_projection) <= MAX_RECEIPT_BYTES
                or sha256(native_projection).hexdigest() != binding):
            raise ValueError("invalid_native_projection")
        if len(coordinates) != 4:
            raise ValueError("invalid_coordinates")
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            if not db.execute(
                "SELECT 1 FROM claims WHERE nonce=? AND request=? AND manifest=? "
                "AND authority=? AND state='claimed'", coordinates
            ).fetchone():
                return None
            nonce = coordinates[0]
            old = db.execute(
                "SELECT binding, raw, signature, native_projection FROM issued WHERE nonce=?", (nonce,)
            ).fetchone()
            if old is not None:
                return old[1:3] if old[0] == binding and old[3] == native_projection else None
            raw, signature = issue()
            if (type(raw) is not bytes or not 1 <= len(raw) <= MAX_RECEIPT_BYTES
                    or type(signature) is not bytes or len(signature) != 64):
                raise ValueError("invalid_receipt")
            db.execute("INSERT INTO issued VALUES (?, ?, ?, ?, ?)",
                       (nonce, binding, raw, signature, native_projection))
            return raw, signature

    def read_current(self, coordinates):
        """Retrieve only an existing receipt, inside an authenticated caller.

        Caller supplies the immutable operator-bound coordinates, not an
        arbitrary cohort or path. This reader has no signing capability.
        """
        _check(*coordinates)
        if len(coordinates) != 4:
            raise ValueError("invalid_coordinates")
        with closing(self._connect()) as db:
            return db.execute(
                "SELECT issued.raw, issued.signature FROM claims "
                "JOIN issued USING (nonce) WHERE nonce=? AND request=? "
                "AND manifest=? AND authority=? AND state='claimed'", coordinates
            ).fetchone()


    def read_native_current(self, coordinates):
        """Read original projection plus signature under one protected ledger snapshot."""
        _check(*coordinates)
        if len(coordinates) != 4:
            raise ValueError("invalid_coordinates")
        with closing(self._connect()) as db:
            row = db.execute(
                "SELECT issued.binding, issued.native_projection, issued.raw, issued.signature "
                "FROM claims JOIN issued USING (nonce) WHERE nonce=? AND request=? AND manifest=? "
                "AND authority=? AND state='claimed' AND issued.native_projection IS NOT NULL",
                coordinates).fetchone()
            if row is None:
                return None
            if type(row[1]) is not bytes or sha256(row[1]).hexdigest() != row[0]:
                raise PermissionError("native_projection_binding_mismatch")
            return row[1:]
