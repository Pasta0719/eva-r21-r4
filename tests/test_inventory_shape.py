"""Detached structural checks only; never imply trusted installation."""
from eva.learning.typed_method_inventory import INVENTORY, _features
from eva.learning.typed_method_inheritance import InheritanceDenied, SLOT, SCOPE
import pytest

def entry(key):
    return {"method_id": key * 64, "method_sha256": "a" * 64, "scope": SCOPE}

def test_order_and_legacy():
    a, b, c = map(entry, "123")
    assert _features({SLOT: a}) == (a,)
    assert _features({SLOT: a, INVENTORY: {"version": 1, "methods": [b, c]}}) == (a,b,c)

@pytest.mark.parametrize("row", [
    {INVENTORY: {"version": 1, "methods": [entry("2")]}},
    {SLOT: entry("1"), INVENTORY: None},
    {SLOT: entry("1"), INVENTORY: {"version": True, "methods": [entry("2")]}},
    {SLOT: entry("1"), INVENTORY: {"version": 1, "methods": [entry("1")]}},
    {SLOT: entry("1"), INVENTORY: {"version": 1, "methods": []}},
    {SLOT: entry("1"), INVENTORY: {"version": 1, "methods": [entry(x) for x in "23456789"]}},
    {SLOT: entry("1"), INVENTORY: {"version": 1, "methods": [entry("z")]}},
])
def test_invalid_inventory_never_falls_back_to_legacy(row):
    with pytest.raises(InheritanceDenied):
        _features(row)

from contextlib import nullcontext
from copy import deepcopy
import sqlite3
from eva.kernel import PRINCIPLE, digest
from eva.learning import proposal_methods
from eva.learning.typed_method_inventory import bind
from eva.learning.typed_method_inheritance import CONTROL, INSTALL, METHOD

class LocalState:
    """Synthetic store and verifier; tests the read-only walk, not real authority."""
    def __init__(self):
        self.rows = {}
        self.db = sqlite3.connect(":memory:")
        self.db.execute("CREATE TABLE devices (body TEXT)")
        self.pointer = None
        self.allowed = set()
        self.requests = []
        self.put("operational", CONTROL, {"enabled": True, "epoch": "active", "_local_experience": True})

    def get(self, table, key, default=None):
        return deepcopy(self.rows.get((table, key), default))

    def put(self, table, key, row):
        self.rows[table, key] = deepcopy(row)

    def identity(self):
        return {"principle": PRINCIPLE, "id": "owner", "current_genome": self.pointer}

    def genome_pointer_epoch(self, owner, key):
        return self.get("genomes", key)["generation"]

    def transaction(self):
        return nullcontext()

    def all(self, *_args, **_kwargs):
        return []

    def row(self, data):
        key = digest({k:v for k,v in data.items() if k != "genome_id"})
        self.put("genomes", key, {**data, "genome_id": key})
        self.pointer = key
        return self.get("genomes", key)

    def later(self, previous, feature=None, seal=None):
        gen = previous["generation"] + 1
        candidate = {**previous, "generation": gen, "parent_genome_ids": [previous["genome_id"]],
                     "created_at": str(gen)}
        if feature is not None:
            mid = feature["method_id"]
            if SLOT not in previous:
                candidate[SLOT] = feature
            else:
                candidate[INVENTORY] = {"version": 1,
                    "methods": [*previous.get(INVENTORY, {}).get("methods", []), feature]}
            candidate["improvement_method_ids"] = [*previous["improvement_method_ids"], mid]
            candidate["validation_results"] = [*previous["validation_results"], seal["proof_ref"]]
        else:
            mid = "ordinary"
        row = self.row(candidate)
        self.put("generation_history", row["genome_id"], {"previous": previous["genome_id"],
            "generation": gen, "created_at": str(gen), "status": "adopted",
            "method": mid, "skills": [], "_local_experience": True})
        if feature is not None:
            self.put("operational", INSTALL + mid, {"feature": feature, "ancestor": row["genome_id"],
                "owner": "owner", "evaluated_parent": previous["genome_id"], "_local_experience": True})
            self.allowed.add((seal["proof_ref"], previous["genome_id"]))
        return row

    def verify(self, store, seal, owner, parent):
        self.requests.append((seal.proof_ref, parent))
        return store is self and owner == "owner" and (seal.proof_ref, parent) in self.allowed


def build():
    s = LocalState()
    root = s.row({"eva_id": "owner", "generation": 1, "parent_genome_ids": [],
                  "created_at": "1", "improvement_method_ids": [], "validation_results": [],
                  "_local_experience": True})
    first = proposal_methods.propose("nums", "num")[0]
    last = proposal_methods.propose("nums", "num")[-1]
    assert first != last
    chosen = []
    for index, plan in enumerate([first, last]):
        h, proof, track = map(digest, (plan, ["proof", index], ["scope", index]))
        seal = {"protocol_ref": digest(["protocol", index]), "proof_ref": proof, "evidence_sha256": "c"*64,
                "applicability_sha256": track, "intent_hash": "d"*64, "plan_hash": h}
        key = digest([SCOPE, h, track])
        method = {"id": key, "kind": "typed_proposal_method", "version": 1,
                  "features": "nums>num", "strategy": SCOPE, "plan": plan, "promotion": seal,
                  "_local_experience": True}
        s.put("operational", METHOD + key, method)
        root = s.later(root, {"method_id": key, "method_sha256": digest(method), "scope": SCOPE}, seal)
        chosen.append((key, plan))
        root = s.later(root)
    return s, chosen

def test_real_shape_and_cold_lineage_with_synthetic_authority():
    s, chosen = build()
    snapshot = deepcopy(s.rows)
    assert bind(s, trusted_installed_verifier=s.verify)() == chosen
    assert len(s.requests) == 4 and len(set(s.requests)) == 2
    assert s.rows == snapshot

def test_interior_authority_loss_blocks_old_materializer():
    s, _ = build()
    m = bind(s, trusted_installed_verifier=s.verify)
    s.allowed.remove(s.requests[0])
    with pytest.raises(InheritanceDenied):
        m()

def test_verifier_cannot_swap_walked_interior_history_before_return():
    s, _ = build()
    head = s.get("genomes", s.pointer)
    interior = head["parent_genome_ids"][0]
    def swap(store, seal, owner, parent):
        row = s.get("generation_history", interior)
        s.put("generation_history", interior, {**row, "method": "replaced"})
        return s.verify(store, seal, owner, parent)
    with pytest.raises(InheritanceDenied):
        bind(s, trusted_installed_verifier=swap)


