"""Read the normal EVA journal without granting authority or choosing actions."""
from pathlib import Path
import json
import sqlite3


class Snapshot:
    def __init__(self, path):
        path = Path(path).resolve()
        self.db = sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)
        self.db.execute("PRAGMA trusted_schema=OFF")
        if self.db.execute("PRAGMA quick_check").fetchone() != ("ok",):
            self.db.close()
            raise ValueError("sqlite_snapshot_not_consistent")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.db.close()

    def get(self, table, key, default=None):
        if table not in {"operational", "events", "skills", "genomes", "generation_history",
                         "evolution_candidates", "learning_results", "experiments", "experience_learning",
                         "observed_documents"}:
            raise ValueError("invalid_evidence_table")
        value = self.db.execute(f"SELECT body FROM {table} WHERE id=?", (key,)).fetchone()
        return json.loads(value[0]) if value else default

    def identity(self):
        value = self.db.execute("SELECT id,born_at,principle,current_genome FROM identity WHERE singleton=1").fetchone()
        if value is None:
            raise ValueError("identity_missing")
        return dict(zip(("id", "born_at", "principle", "current_genome"), value))

    def genome(self):
        return self.get("genomes", self.identity()["current_genome"]) or {}


def sessions(store):
    for ident, body in store.db.execute("""
        SELECT id, body FROM operational WHERE json_extract(body,'$.kind')='cognition_session'
        ORDER BY updated,id
    """):
        yield ident, json.loads(body)


def acquisitions(store, previous):
    current = store.genome().get("inherited_skill_ids", ())
    for ident, session in sessions(store):
        for entry in session["journal"]:
            proof = entry.get("parent_result_binding")
            skills = entry.get("skill_ids", ())
            if (entry.get("action") == "learn" and entry.get("kind") == "skill_result"
                    and entry.get("status") in {"applied", "adopted"} and not entry.get("cached")
                    and proof and len(skills) == 1
                    and skills[0] in current and skills[0] not in previous):
                yield ident, entry


def uses(store, skill):
    for ident, session in sessions(store):
        for entry in session["journal"]:
            if (entry.get("action") == "calculate" and entry.get("kind") == "measured_result"
                    and entry.get("status") == "reproduced" and skill in entry.get("skill_ids", ())
                    and entry.get("isolated_outcome_receipt")):
                yield ident, entry


def inventory(store):
    genome = store.genome()
    return {
        "identity": store.identity(), "genome": genome["genome_id"], "generation": genome["generation"],
        "skills": {key: store.get("skills", key) for key in genome["inherited_skill_ids"]},
    }
