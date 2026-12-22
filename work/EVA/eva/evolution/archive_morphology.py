"""Static typed morphology, not execution, semantic novelty, or authority."""
import re
import sqlite3

from ..dsl import validate
from ..kernel import digest
from ..learning import structure
from .archive_inspection import _prepare

_PROGRAM_KEYS = {"input_type", "output_type", "ast"}
_SHA = re.compile(r"[0-9a-f]{64}\Z")
_SKILL_LIMIT = 72
_RECORD_BYTES = 4 * 1024 * 1024
_LOOKUP_BYTES = 12 * 1024 * 1024


class RetainedCalls:
    """Resolve content-addressed old programs only when validation needs them."""

    def __init__(self, store):
        self.store = store
        self.cache = {}
        self.bytes_left = _LOOKUP_BYTES

    def get(self, key, default=None):
        if type(key) is not str or not _SHA.fullmatch(key):
            return default
        if key not in self.cache:
            if len(self.cache)>=_SKILL_LIMIT or not self.bytes_left:
                return default
            self.cache[key] = None
            row = self.store.db.execute("""
                SELECT CASE WHEN length(CAST(body AS BLOB))<=? THEN CAST(body AS BLOB) END AS limited
                FROM skills WHERE id=?
            """, (min(_RECORD_BYTES,self.bytes_left),key)).fetchone()
            raw = row["limited"] if row else None
            if raw is not None:
                self.bytes_left -= len(raw)
            record = _prepare(raw)
            if record is not None and record.get("id")==key:
                task, program = record.get("task"), record.get("executable_representation")
                if (type(task) is str and 1<=len(task)<=120 and _exact(program)
                        and digest([task,program])==key):
                    self.cache[key] = program
        program = self.cache.get(key)
        return program if program is not None else default


def _exact(program):
    return type(program) is dict and program.keys()==_PROGRAM_KEYS


def validated_structure(program,calls=None):
    """Check the production DSL type/arity/depth rules; never run the AST."""
    if not _exact(program):
        return None
    try:
        validate(program,calls)
        # Preserve the existing operator-tree metric, intentionally ignoring
        # constant values and semantic differences between two same-shaped
        # programs. The optional behavioral oracle is a separate test.
        return repr(structure(program["ast"]))
    except (KeyError,ValueError,TypeError,AttributeError,ArithmeticError,RecursionError,sqlite3.Error):
        return None
