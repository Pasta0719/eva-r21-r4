"""Local, bounded inventory of literal single-token inputs at the HTTP boundary.

This is not an independent approval or a proof about model training, other
processes, attachments, paraphrases or arbitrary evaluation input types.
"""
import hashlib
import json
import re
import sqlite3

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


# Generated numeric inputs are bounded integers. Track alternate JSON spellings
# and signs in addition to (never instead of) the existing literal journal.
NUMBER=re.compile(r"[+-]?[0-9]+(?:[.][0-9]+)?(?:[eE][+-]?[0-9]+)?")
def numeric_keys(fields):
    from decimal import Decimal
    for value in _strings(fields):
        for hit in NUMBER.finditer(value):
            if len(hit[0])>96:raise ValueError("numeric_capture_outside_scope")
            n=Decimal(hit[0]).copy_abs()
            if 10000<=n<=99999 and n==n.to_integral_value():
                yield literal(str(int(n)))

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


def typed_atoms(value):
    if type(value) is int and 10000<=abs(value)<=99999:
        return {literal(str(abs(value)))}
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
    if type(value) is list and 1<=len(value)<=12 and all(type(x) in (int,str) for x in value):
        return set().union(*(typed_atoms(x) for x in value))
    raise ValueError("atom_out_of_scope")

class WireExposure:
    def __init__(self, path, identity, *, fresh=False):
        self.identity = identity
        self.db = None
        if path.is_symlink() or not (fresh or path.is_file()):
            return
        if fresh and path.exists():
            return
        db = sqlite3.connect(path if fresh else path.as_uri() + "?mode=rw", uri=not fresh)
        try:
            if fresh:
                db.executescript("""
                    CREATE TABLE coverage(identity TEXT PRIMARY KEY, calls INTEGER, head TEXT, incomplete INTEGER);
                    CREATE TABLE tokens(id TEXT PRIMARY KEY);
                    CREATE TABLE typed_capture(version INTEGER);
                    INSERT INTO typed_capture VALUES(1);
                """)
                db.execute("INSERT INTO coverage VALUES (?,0,?,0)", (identity, digest([FORMAT, identity])))
                db.commit()
            if db.execute("SELECT identity FROM coverage").fetchall() == [(identity,)]:
                self.db = db
        finally:
            if self.db is None:
                db.close()

    async def before_request(self, request):
        if request.method != "POST" or self.db is None:
            return
        try:
            body = request.content
            if len(body) > 512_000:
                raise ValueError("wire_capture_size")
            fields = json.loads(body)
            if not isinstance(fields, dict) or any(marker in body for marker in (b"data:image/", b'"image_url"', b'"images"')):
                raise ValueError("wire_capture_non_text")
            keys = {literal(match.group()) for s in _strings(fields) for match in TOKEN.finditer(s)
                    if len(match.group()) <= 60}
            if self.db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='typed_capture'").fetchone():
                # Reparse JSON numbers without floating point conversion.
                keys.update(numeric_keys(json.loads(body,parse_int=str,parse_float=str)))
            with self.db:
                _, calls, head, incomplete = self.db.execute("SELECT * FROM coverage").fetchone()
                if incomplete:
                    return
                self.db.executemany("INSERT OR IGNORE INTO tokens VALUES (?)", ((key,) for key in keys))
                if self.db.execute("SELECT count(*) FROM tokens").fetchone()[0] > MAX_TOKENS:
                    raise ValueError("wire_capture_token_limit")
                head = digest([head, hashlib.sha256(body).hexdigest()])
                self.db.execute("UPDATE coverage SET calls=?, head=?", (calls + 1, head))
        except (ValueError, TypeError, sqlite3.Error, RecursionError):
            try:
                with self.db:
                    self.db.execute("UPDATE coverage SET incomplete=1")
            except sqlite3.Error:
                # A history write that did not commit must not be followed by
                # a request that bypasses the history, including after restart.
                raise RuntimeError("daily_wire_capture_persistence_unavailable") from None

    def snapshot(self, requests, seen):
        if self.db is None:
            return None
        _, calls, head, incomplete = self.db.execute("SELECT * FROM coverage").fetchone()
        if not calls or incomplete or len(seen) > 2000:
            return None
        return {"format": FORMAT, "identity": self.identity, "calls": calls, "head": head,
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
            raise ValueError("evaluation_wire_inventory_incomplete")
        if snapshot.get("typed_capture") != "bounded-atoms/1":
            raise ValueError("evaluation_wire_typed_capture_unavailable")
        known = set(snapshot["literal_fields"])
        for value in values:
            # Typed atoms cover num/nums/text/texts/graph inputs exactly as
            # the supply side checks them; anything outside that bounded
            # scope still raises instead of silently passing.
            if typed_atoms(value) & known:
                return True
        return False

    def close(self):
        if self.db is not None:
            self.db.close()
            self.db = None
