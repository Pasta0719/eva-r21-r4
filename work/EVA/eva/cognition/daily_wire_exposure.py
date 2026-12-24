"""Local, bounded inventory of literal single-token inputs at the HTTP boundary.

This is not an independent approval or a proof about model training, other
processes, attachments, paraphrases or arbitrary evaluation input types.
"""
import hashlib
import json
import re
import sqlite3
from datetime import datetime, timezone

from ..kernel import digest

FORMAT = "eva-daily-wire-exposure/1"
MAX_TOKENS = 6000
CHECK = "daily-ascii-field/1"
TOKEN = re.compile(r"[A-Za-z0-9-]+")


def literal(value):
    return digest([CHECK, value.strip(" ").lower()])


def _strings(value):
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _strings(child)
    elif isinstance(value, list):
        for child in value:
            yield from _strings(child)


# Generated numeric inputs are bounded integers, plus bounded fractions
# with a five-digit mantissa (last digit nonzero) at scales 10^-5..10^-8
# (0.12345, 0.012345, ...) used where a saturating kind such as clip01
# needs interior values to reach three distinct answers.  A fraction's
# atom is the digit token of its canonical spelling (12345, 012345,
# ...), which the literal journal has always captured, so inventories
# recorded before fractions existed still cover them; at the 10^-5
# scale that token is also the integer mantissa's atom, which is
# stricter, never weaker.  Track alternate JSON spellings and signs in
# addition to (never instead of) the existing literal journal.
NUMBER=re.compile(r"[+-]?(?:[0-9]+(?:[.][0-9]+)?|[.][0-9]+)(?:[eE][+-]?[0-9]+)?")
def numeric_keys(fields):
    from decimal import Decimal
    for value in _strings(fields):
        for hit in NUMBER.finditer(value):
            if len(hit[0])>96:raise ValueError("numeric_capture_outside_scope")
            n=Decimal(hit[0]).copy_abs()
            if 10000<=n<=99999 and n==n.to_integral_value():
                yield literal(str(int(n)))
            for exponent in range(4) if n<1 else ():
                scaled=n*10**(5+exponent)
                if (10000<=scaled<=99999
                        and scaled==scaled.to_integral_value()
                        and int(scaled)%10):
                    yield literal("0"*exponent+str(int(scaled)))

# Research documents: "label=value label=value" (documents joined by
# " | " in a text input).  The exposure atoms are the planted values;
# field labels are shared vocabulary, not holdout content.
RESEARCH_DOC = re.compile(
    r"[^\s=|]{1,30}=[A-Za-z0-9-]{1,60}"
    r"(?: [^\s=|]{1,30}=[A-Za-z0-9-]{1,60})*")
RESEARCH_VALUE = re.compile(r"[^\s=|]{1,30}=([A-Za-z0-9-]{1,60})")


def research_atoms(value):
    """Planted-value atoms for a research document input, or None."""
    if type(value) is str:
        docs = value.split(" | ")
        if 1 <= len(docs) <= 6 and all(
                RESEARCH_DOC.fullmatch(doc) for doc in docs):
            return {literal(hit) for doc in docs
                    for hit in RESEARCH_VALUE.findall(doc)}
    if type(value) is list and 1 <= len(value) <= 6 and all(
            type(doc) is str and RESEARCH_DOC.fullmatch(doc)
            for doc in value):
        return {literal(hit) for doc in value
                for hit in RESEARCH_VALUE.findall(doc)}
    return None


# General evaluation worlds are free-text prose with planted token values.
# The exposure atoms are those tokens; shared Japanese vocabulary is not
# holdout content.  Only prose carrying the general-world sentence forms
# qualifies, so other text inputs keep their existing scope checks.
GENERAL_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9-]{5,59}")
GENERAL_MARKER = ("である。", "と報告されている。", "となっている。")


def general_atoms(value):
    """Planted-token atoms for a general prose input, or None."""
    docs = value if type(value) is list else [value]
    if not (1 <= len(docs) <= 8 and all(type(doc) is str for doc in docs)):
        return None
    if not all(any(marker in doc for marker in GENERAL_MARKER)
               for doc in docs):
        return None
    atoms = {literal(hit) for doc in docs
             for hit in GENERAL_TOKEN.findall(doc)}
    atoms.update(literal(hit) for doc in docs
                 for hit in re.findall(r"(?<!\d)\d{5}(?!\d)", doc))
    return atoms or None


def _fraction_atom(value):
    """Digit-token atom of a bounded fraction, or None."""
    for exponent in range(4):
        scaled=abs(value)*10**(5+exponent)
        mantissa=round(scaled)
        if 10000<=mantissa<=99999 and mantissa%10 \
                and abs(scaled-mantissa)<=1e-6:
            return literal("0"*exponent+str(mantissa))
    return None


def typed_atoms(value):
    if type(value) is int and 10000<=abs(value)<=99999:
        return {literal(str(abs(value)))}
    if type(value) is float:
        atom=_fraction_atom(value)
        if atom is not None:
            return {atom}
    if type(value) is str and re.fullmatch(r" *[A-Za-z0-9-]{1,60} *",value):
        return {literal(value)}
    atoms = research_atoms(value)
    if atoms is not None:
        return atoms
    atoms = general_atoms(value)
    if atoms is not None:
        return atoms
    if type(value) is dict and set(value)=={"root"}:
        value=value["root"]
    if type(value) is list and 1<=len(value)<=12 and all(type(x) in (int,str,float) for x in value):
        return set().union(*(typed_atoms(x) for x in value))
    raise ValueError("atom_out_of_scope")

def _has_image(value):
    """Structural image-part detection.

    A substring scan treated ordinary text mentioning "image_url" or
    "data:image/" as an uncapturable attachment, closing the epoch on
    every such conversation and stopping supply until the topic moved
    on.  Only actual image parts (typed parts, image_url fields, or
    data: image payloads as values) are outside text capture.
    """
    if isinstance(value, str):
        return value.startswith("data:image/")
    if isinstance(value, list):
        return any(_has_image(child) for child in value)
    if isinstance(value, dict):
        if value.get("type") in {"image_url", "input_image", "image"}:
            return True
        for key, child in value.items():
            if key == "image_url" and isinstance(child, (dict, str)):
                return True
            if key == "images" and isinstance(child, list) and child:
                return True
            if _has_image(child):
                return True
    return False


class WireExposure:
    """Wire inventory with exposure epochs.

    An epoch is a period during which every model request is captured.
    Material generated *after* an epoch starts, with the epoch mixed into
    its generation stream (supply side), cannot have been seen before the
    epoch: its planted values did not exist yet in that form.  That causal
    fact is what lets recording start on an existing profile, or restart
    after a capture gap, without pretending the unrecorded past was
    recorded.  The gap itself stays on record (epoch_reason/gap_reason);
    only epoch-generated material may rely on the epoch, and the supply
    side enforces the mixing.
    """

    def __init__(self, path, identity, *, fresh=False):
        self.identity = identity
        self.db = None
        self.reason = None
        if path.is_symlink():
            self.reason = "wire_path_symlink"
            return
        creating = not path.is_file()
        if fresh and path.exists():
            self.reason = "wire_exists_for_fresh_profile"
            return
        try:
            db = sqlite3.connect(path if creating else path.as_uri() + "?mode=rw",
                                 uri=not creating)
        except sqlite3.Error:
            self.reason = "wire_db_unopenable"
            return
        try:
            if creating:
                db.executescript("""
                    CREATE TABLE coverage(identity TEXT PRIMARY KEY, calls INTEGER, head TEXT, incomplete INTEGER);
                    CREATE TABLE tokens(id TEXT PRIMARY KEY);
                    CREATE TABLE typed_capture(version INTEGER);
                    INSERT INTO typed_capture VALUES(1);
                """)
                db.execute("INSERT INTO coverage VALUES (?,0,?,0)",
                           (identity, digest([FORMAT, identity])))
                db.commit()
            cols = {row[1] for row in db.execute("PRAGMA table_info(coverage)")}
            for name, decl in (("epoch", "INTEGER"), ("epoch_started_at", "TEXT"),
                               ("epoch_reason", "TEXT"), ("gap_reason", "TEXT")):
                if name not in cols:
                    db.execute(f"ALTER TABLE coverage ADD COLUMN {name} {decl}")
            rows = db.execute("SELECT identity FROM coverage").fetchall()
            if rows != [(identity,)]:
                self.reason = "wire_identity_mismatch"
                return
            if creating or db.execute(
                    "SELECT epoch FROM coverage").fetchone()[0] is None:
                reason = "fresh_profile" if fresh else "pre_epoch_unrecorded"
                db.execute("UPDATE coverage SET epoch=1, epoch_started_at=?,"
                           " epoch_reason=?", (self._now(), reason))
                db.commit()
            self.db = db
        except sqlite3.Error:
            self.reason = "wire_db_unopenable"
        finally:
            if self.db is None:
                db.close()

    @staticmethod
    def _now():
        return datetime.now(timezone.utc).isoformat()

    def _row(self):
        return self.db.execute(
            "SELECT calls, head, incomplete, epoch, epoch_started_at,"
            " epoch_reason, gap_reason FROM coverage").fetchone()

    def _start_epoch(self, reason):
        """Close the current epoch after a capture gap and open the next.

        Tokens captured so far stay in the inventory (they only make the
        overlap check stricter); the epoch counter and start time move so
        supply-side generation mixes in a value that postdates the gap.
        """
        _calls, head, _inc, epoch, _at, _er, _gap = self._row()
        self.db.execute(
            "UPDATE coverage SET calls=0, incomplete=0, epoch=?,"
            " epoch_started_at=?, epoch_reason=?, gap_reason=?",
            ((epoch or 1) + 1, self._now(), "after_capture_gap", reason))
        self.db.commit()

    async def before_request(self, request):
        if request.method != "POST" or self.db is None:
            return
        try:
            body = request.content
            if len(body) > 512_000:
                raise ValueError("wire_capture_size")
            fields = json.loads(body)
            if not isinstance(fields, dict) or _has_image(fields):
                raise ValueError("wire_capture_non_text")
            keys = {literal(match.group()) for s in _strings(fields) for match in TOKEN.finditer(s)
                    if len(match.group()) <= 60}
            if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='typed_capture'").fetchone():
                keys.update(numeric_keys(json.loads(body,parse_int=str,parse_float=str)))
            calls, head, incomplete, *_ = self._row()
            if incomplete:
                # A past gap closed the previous epoch; this request is
                # the first captured one of the next epoch.
                self._start_epoch(self._row()[6] or "capture_gap")
                calls, head = 0, self._row()[1]
            existing = self.db.execute(
                "SELECT count(*) FROM tokens").fetchone()[0]
            if existing + len(keys) > MAX_TOKENS and len(keys) <= MAX_TOKENS:
                # Inventory full: roll to a new epoch and capture this
                # request as its first call, instead of marking a gap
                # and waiting for a later request that may not come
                # while EVA is idle.  Epoch-mixed generation keeps
                # unseen-ness causal, so dropping the old inventory at
                # the epoch boundary is not a relaxation.
                with self.db:
                    self.db.execute("DELETE FROM tokens")
                self._start_epoch("wire_capture_token_limit")
                calls, head = 0, self._row()[1]
            with self.db:
                self.db.executemany("INSERT OR IGNORE INTO tokens VALUES (?)", ((key,) for key in keys))
                if self.db.execute("SELECT count(*) FROM tokens").fetchone()[0] > MAX_TOKENS:
                    raise ValueError("wire_capture_token_limit")
                head = digest([head, hashlib.sha256(body).hexdigest()])
                self.db.execute("UPDATE coverage SET calls=?, head=?", (calls + 1, head))
        except (ValueError, TypeError, sqlite3.Error, RecursionError) as exc:
            reason = str(exc) if type(exc) is ValueError and str(exc) else type(exc).__name__
            try:
                with self.db:
                    if reason == "wire_capture_token_limit":
                        # Inventory full: roll to a new epoch and drop the
                        # old inventory.  Epoch-mixed generation keeps
                        # unseen-ness causal, so this is not a relaxation.
                        self.db.execute("DELETE FROM tokens")
                        self.db.execute("UPDATE coverage SET incomplete=1, gap_reason=?",
                                        (reason,))
                    else:
                        self.db.execute("UPDATE coverage SET incomplete=1, gap_reason=?",
                                        (reason,))
            except sqlite3.Error:
                raise RuntimeError("daily_wire_capture_persistence_unavailable") from None

    def status_reason(self, requests=(), seen=()):
        """Specific code for why no snapshot, or None when one is available."""
        if self.db is None:
            return self.reason or "wire_unavailable"
        calls, _head, incomplete, *_ = self._row()
        if incomplete:
            return "wire_capture_gap:" + (self._row()[6] or "unknown")
        if not calls:
            return "wire_no_calls_in_epoch"
        return None

    def snapshot(self, requests, seen):
        if self.db is None:
            return None
        calls, head, incomplete, epoch, started, epoch_reason, gap = self._row()
        if not calls or incomplete:
            return None
        return {"format": FORMAT, "identity": self.identity, "calls": calls, "head": head,
                "epoch": epoch or 1, "epoch_started_at": started,
                "epoch_reason": epoch_reason, "gap_reason": gap,
                "requests": sorted(row["id"] for row in requests if row["identity"] == self.identity
                                   and row["status"] == "pending_independent_material"),
                "seen": sorted(seen), "literal_fields": [row[0] for row in
                                    self.db.execute("SELECT id FROM tokens ORDER BY id")]}

    def typed_snapshot(self,requests,seen):
        result=self.snapshot(requests,seen)
        if result and self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='typed_capture'").fetchone():
            if self.db.execute("SELECT version FROM typed_capture").fetchall()==[(1,)]:
                result["typed_capture"]="bounded-atoms/1"
        return result

    def rejects(self, values):
        snapshot = self.typed_snapshot([], set())
        if snapshot is None:
            raise ValueError("evaluation_wire_inventory_incomplete:"
                             + (self.status_reason() or "unknown"))
        if snapshot.get("typed_capture") != "bounded-atoms/1":
            raise ValueError("evaluation_wire_typed_capture_unavailable")
        known = set(snapshot["literal_fields"])
        for value in values:
            if typed_atoms(value) & known:
                return True
        return False

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
