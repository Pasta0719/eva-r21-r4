"""Read-only bounded self-structure for local reasoning, never control handles."""
from dataclasses import dataclass
from sqlite3 import Error as SQLiteError
from types import MappingProxyType

from ..kernel import PRINCIPLE, digest
from .development_records import _OWNER, _read_snapshot, _ref

FORMAT = "eva-self-structure/1"
CATALOGUE_FORMAT = "eva-declared-mechanisms/1"


@dataclass(frozen=True)
class Mechanism:
    dependencies: tuple[str, ...]
    boundary: str


# IDs describe dependency relationships in this build. The catalogue does
# not prove that a mechanism is enabled or that it ran for this individual.
CATALOGUE = MappingProxyType({
    "identity": Mechanism((), "canonical_identity_dna"),
    "memory": Mechanism(("identity",), "scoped_records"),
    "research": Mechanism(("memory", "execution"), "measure_via_execution"),
    "execution": Mechanism(("memory",), "isolated_typed_operations"),
    "learning": Mechanism(("execution", "memory"), "candidate_not_adoption"),
    "evaluation": Mechanism(("execution", "learning"), "separate_private_authority"),
    "adoption": Mechanism(("identity", "evaluation"), "verified_transition_only"),
    "inheritance": Mechanism(("identity", "adoption"), "reopen_then_verify"),
})
_CATALOGUE_PIN = digest([CATALOGUE_FORMAT,
                         [(key, value.dependencies, value.boundary) for key, value in CATALOGUE.items()]])


def read(store, *, roles, local):
    """Read a small mechanism subset plus canonical observation coordinates.

    No raw observations, evaluation or role material, mutable preferences,
    or action/deployment handles. No inference of live availability.
    """
    if (local is not True or type(roles) is not tuple or not 1 <= len(roles) <= 2
            or not all(type(key) is str and key in CATALOGUE for key in roles)
            or len(set(roles)) != len(roles)):
        return None
    with _read_snapshot(store):
        state = store.self_state()
        if state.get("status") != "ok":
            return None
        identity, genome = state["identity"], state["genome"]
        owner, head, generation = identity["id"], genome["genome_id"], genome["generation"]
        if (type(owner) is not str or not _OWNER.fullmatch(owner) or not _ref(head)
                or identity.get("principle") != PRINCIPLE):
            return None
        epoch = store.genome_pointer_epoch(owner, head)
        if type(epoch) is not int or epoch < 0:
            return None
        # The row is an index/readback, not independent proof of adoption.
        try:
            current = store.get("generation_history",head)
        except (SQLiteError, ValueError, TypeError):
            history = "read_error"
        else:
            history = "unavailable"
            if type(current) is dict and type(current.get("generation")) is int:
                history = ("head_generation_matches" if current["generation"] == generation
                           else "head_generation_conflict")
        return {
            "format": FORMAT, "catalogue": CATALOGUE_FORMAT, "catalogue_sha256": _CATALOGUE_PIN,
            "owner": owner, "genome_at_observation": head,
            "generation_at_observation": generation, "epoch_at_observation": epoch,
            "source": "canonical_identity_and_dna_pointer", "history_index": history,
            "scope": "read_only_roles_not_live_authority",
            "roles": [{"role":key,"requires":list(CATALOGUE[key].dependencies),
                       "boundary":CATALOGUE[key].boundary} for key in roles],
        }


def projection(snapshot):
    """Drop duplicate identity coordinates and internal digest from wire."""
    if snapshot is None:
        return None
    return {key:snapshot[key] for key in ("catalogue","history_index","scope","roles")}


def for_reasoner(store, *, roles):
    return projection(read(store,roles=roles,local=True))
