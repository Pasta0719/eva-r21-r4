"""Versioned common-memory references, never evaluator or installer authority.

The experience adapter is the first writer. The other layer kinds reserve
distinct contracts; reserving a kind does not implement that layer.
"""
from contextlib import contextmanager
from enum import StrEnum
import re

from ..kernel import digest
from .research_trial import eligible_sources, experience_projection
from .stall_evidence import locator


class Layer(StrEnum):
    EXPERIENCE = "experience"
    ABILITY = "ability"
    META_LEARNING = "meta_learning"
    SELF_DESIGN = "self_design"
    INHERITANCE = "inheritance"
    OPEN_ENDED = "open_ended"


class Evidence(StrEnum):
    PROPOSED = "proposed"
    LOCAL_MEASUREMENT = "local_measurement"
    INDEPENDENT_DECISION = "independent_decision"
    VERIFIED_INSTALL = "verified_install"
    OBSERVED_USE = "observed_use"
    INDEPENDENT_CONTRIBUTION = "independent_contribution"


KIND = "development_experience_ref"
FORMAT = "eva-development-experience/1"
PREFIX = KIND + ":"
JOURNAL_FIELD = "development_experience_format"
_HASH = re.compile(r"[0-9a-f]{64}\Z")
_OWNER = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}\Z")


def _ref(value, prefix=""):
    return (type(value) is str and value.startswith(prefix)
            and _HASH.fullmatch(value[len(prefix):]) is not None)


def _entry(store, session, entry, *, legacy=False):
    if (type(entry) is not dict
            or (JOURNAL_FIELD in entry if legacy else entry.get(JOURNAL_FIELD) != FORMAT)
            or not _ref(session, "cognition-session:")
            or not _ref(entry.get("isolated_outcome_receipt"), "cognition-stall:")
            or not _ref(entry.get("execution_key"))
            or type(entry.get("provenance")) is not list):
        return None
    receipt_key = entry["isolated_outcome_receipt"]
    receipt = store.get("operational", receipt_key)
    parent = store.get("operational", session)
    if type(receipt) is not dict or type(parent) is not dict or parent.get("id") != session:
        return None
    journal, position = parent.get("journal"), receipt.get("journal_size")
    proof = ("phase", "output_hash", "execution_hash", "adopted_source_receipt",
             "evidence_locations", "paired_research_hash")
    proof += tuple(k for k in ("research_method_sha256", "research_inputs") if k in receipt)
    if (type(journal) is not list or type(position) is not int or not 1 <= position <= len(journal)
            or journal[position-1] != entry or type(entry.get("outputs")) is not list
            or receipt.get("phase") != "calculate" or receipt.get("output_hash") != digest(entry["outputs"])
            or not all(k in receipt for k in proof)
            or locator(session, "isolated_outcome", "reproduced", position,
                       {k: receipt[k] for k in proof}) != receipt_key):
        return None
    return experience_projection(store, {**entry, "session_id": session},
                                 entry["provenance"])


def retain_measured_experience(store, session, entry):
    """Add a detached reference inside the ordinary calculation transaction."""
    if not store.db.in_transaction or not _entry(store, session, entry):
        return None
    state = store.self_state()
    if state["status"] != "ok":
        return None
    owner, dna = state["identity"]["id"], state["genome"]
    epoch = store.genome_pointer_epoch(owner, dna["genome_id"])
    if type(owner) is not str or not _OWNER.fullmatch(owner) or epoch is None:
        return None
    row = {
        "kind": KIND, "format": FORMAT, "layer": Layer.EXPERIENCE,
        "evidence": Evidence.LOCAL_MEASUREMENT, "_local_experience": True,
        "owner": owner, "genome_at_observation": dna["genome_id"],
        "generation_at_observation": dna["generation"], "epoch_at_observation": epoch,
        "session": session, "receipt": entry["isolated_outcome_receipt"],
        "execution": entry["execution_key"], "entry_digest": digest(entry),
    }
    key = PREFIX + digest(row)
    before = store.get("operational", key)
    if before is None:
        with store.local_experience():
            store.put("operational", key, row)
    elif before != row:
        return None
    return key


def measured_experience(store, key, *, expected_entry_digest=None):
    """Revalidate the original ordinary journal entry, including source scope.

    This is owner-local history. A reference's observed generation is not
    an assertion that a skill survived, or that the current head descends
    from it. An unavailable reference is not a negative evaluation.
    """
    if not _ref(key, PREFIX):
        return None
    with _read_snapshot(store):
        return _read_measured_experience(store, key, expected_entry_digest)


@contextmanager
def _read_snapshot(store):
    if store.db.in_transaction:
        yield
        return
    # A deferred SQLite read snapshot does not request a write lock.
    store.db.execute("BEGIN")
    try:
        yield
    finally:
        store.db.rollback()


def legacy_experience(store, session_id, receipt_id, expected_entry_digest):
    """Earlier unmarked entries need the same receipt/position/output checks."""
    if not (_ref(session_id, "cognition-session:") and _ref(receipt_id, "cognition-stall:")
            and _ref(expected_entry_digest)):
        return None
    with _read_snapshot(store):
        entry = _find_entry(store, session_id, receipt_id)
        if (entry and entry.get("isolated_outcome_receipt") == receipt_id
                and digest(entry) == expected_entry_digest):
            return _entry(store, session_id, entry, legacy=True)
        return None


def _find_entry(store, session_id, receipt_id):
    session = store.get("operational", session_id, {})
    if type(session) is not dict or session.get("id") != session_id:
        return None
    journal = session.get("journal")
    receipt = store.get("operational", receipt_id, {})
    position = receipt.get("journal_size") if type(receipt) is dict else None
    if type(journal) is not list or type(position) is not int or not 1 <= position <= len(journal):
        return None
    event = journal[position - 1]
    return event if type(event) is dict else None


def _read_measured_experience(store, key, expected_entry_digest):
    row = store.get("operational", key)
    if (type(row) is not dict or set(row) != {
            "kind", "format", "layer", "evidence", "_local_experience", "owner",
            "genome_at_observation", "generation_at_observation", "epoch_at_observation",
            "session", "receipt", "execution", "entry_digest"}
            or row["kind"] != KIND or row["format"] != FORMAT
            or row["layer"] != Layer.EXPERIENCE or row["evidence"] != Evidence.LOCAL_MEASUREMENT
            or row["_local_experience"] is not True
            or not _ref(row["genome_at_observation"])
            or type(row["generation_at_observation"]) is not int or row["generation_at_observation"] < 1
            or type(row["epoch_at_observation"]) is not int or row["epoch_at_observation"] < 0
            or not _ref(row["session"], "cognition-session:")
            or not _ref(row["receipt"], "cognition-stall:")
            or not _ref(row["execution"]) or not _ref(row["entry_digest"])
            or (expected_entry_digest is not None and row["entry_digest"] != expected_entry_digest)
            or key != PREFIX + digest(row)):
        return None
    state = store.self_state()
    if state["status"] != "ok" or row["owner"] != state["identity"]["id"]:
        return None
    event = _find_entry(store, row["session"], row["receipt"])
    if (type(event) is not dict or event.get("isolated_outcome_receipt") != row["receipt"]
            or event.get("execution_key") != row["execution"] or digest(event) != row["entry_digest"]):
        return None
    return _entry(store, row["session"], event)
