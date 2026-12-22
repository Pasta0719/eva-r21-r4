"""Read-only pre-admission for the isolated first-origin standing experiment.

The outer grant binds a live measured alternate to exact inner independent
source custody. It is never an outcome receipt and does not reserve a claim.
"""
import json
import time

from ..kernel import canonical, digest
from ..memory import METHOD_CUSTODY_RECOVERY_ERA
from .first_method_alternate import verified_alternate
from .independent_source_custody import Attestation, DECLARATION, DOMAIN as CUSTODY
from .local_custodian_trust import current_local_custodian
from .method_lifecycle import _hex
from .method_selection_binding import Selection
from .ordinary_setback import COMPLETED
from .qualified_method_admission import _official_recovery_era
from .shadow_admission import AdmissionError
from .standing_method_review import CLAIM_PREFIX

DOMAIN = "eva-first-standing-method-scope/2"
FOLLOWUP_DOMAIN = "eva-first-standing-method-followup-scope/1"
_PREDECESSOR = {"predecessor_decision", "predecessor_terminal_sha256", "predecessor_sourcepack"}
_ROUND = {"round"}
_FIELDS = {"type", "owner", "parent", "epoch", "trust", "recovery", "seal", "intent",
           "plan", "catalog", "family", "initial_sourcepack", "trial_sourcepack", "decision",
           "expires", "groups_sha256", "custody_sha256"}


def _scope(raw, signature, groups, approved_catalog, trial_sourcepack, *, predecessor_sourcepack=None):
    if (type(raw) is not str or not 1 <= len(raw.encode()) <= 8192
            or type(signature) is not bytes or len(signature) != 64
            or type(groups) is not str or not 1 <= len(groups.encode()) <= 65536
            or type(approved_catalog) is not dict
            or not _hex(trial_sourcepack)):
        raise AdmissionError("first_standing_invalid_message")
    row = json.loads(raw)
    followup = predecessor_sourcepack is not None
    if (type(row) is not dict or row.keys() != (_FIELDS | _PREDECESSOR | _ROUND if followup else _FIELDS)
            or canonical(row) != raw or row["type"] != (FOLLOWUP_DOMAIN if followup else DOMAIN)
            or row["family"] not in ("absolute_sum", "absolute_median")
            or not all(_hex(row[k]) for k in (
                "intent", "plan", "catalog", "initial_sourcepack", "trial_sourcepack",
                "decision", "groups_sha256", "custody_sha256"))
            or (followup and (not all(_hex(row[k]) for k in _PREDECESSOR)
                or type(row["round"]) is not int or not 2 <= row["round"] <= 64
                or row["predecessor_sourcepack"] != predecessor_sourcepack
                or len({row["initial_sourcepack"], trial_sourcepack, predecessor_sourcepack}) != 3
                or row["decision"] == row["predecessor_decision"]))
            or type(row["seal"]) is not str or not row["seal"].startswith(COMPLETED)
            or not _hex(row["seal"].removeprefix(COMPLETED))
            or row["initial_sourcepack"] == trial_sourcepack
            or row["trial_sourcepack"] != trial_sourcepack
            or row["catalog"] != digest(approved_catalog) or row["groups_sha256"] != digest(groups)
            or type(row["epoch"]) is not int or row["epoch"] < 0
            or type(row["expires"]) is not int or not time.time() < row["expires"]):
        raise AdmissionError("first_standing_invalid_scope")
    return row


def verify(store, raw, signature, groups, evidence, *, approved_catalog, trial_sourcepack):
    """Return exact Selection, claim key, and scope; never read cohort labels."""
    return _verify(store, raw, signature, groups, evidence, approved_catalog=approved_catalog,
                   trial_sourcepack=trial_sourcepack)


def verify_followup(store, raw, signature, groups, evidence, *, approved_catalog, trial_sourcepack,
                    predecessor_sourcepack, predecessor_decision, predecessor_terminal_sha256):
    """Verify a fresh signed follow-up only before measurement.

    The protected caller supplies the predecessor pack from its authenticated
    consumed trial (never from the new grant or model). Does NOT reserve claims,
    publish/replace operator authority, or open any cohort.
    """
    if not all(map(_hex,(predecessor_sourcepack,predecessor_decision,predecessor_terminal_sha256))):
        raise AdmissionError("first_standing_followup_missing_predecessor_scope")
    return _verify(store, raw, signature, groups, evidence, approved_catalog=approved_catalog,
                   trial_sourcepack=trial_sourcepack, predecessor_sourcepack=predecessor_sourcepack,
                   predecessor=(predecessor_decision,predecessor_terminal_sha256))


def _verify(store, raw, signature, groups, evidence, *, approved_catalog, trial_sourcepack,
            predecessor_sourcepack=None, predecessor=None, own_measurement=None):
    row = _scope(raw, signature, groups, approved_catalog, trial_sourcepack,
                 predecessor_sourcepack=predecessor_sourcepack)
    if (type(evidence) is not Attestation or type(evidence.signature) is not bytes
            or len(evidence.signature) != 64 or type(evidence.statement) is not dict):
        raise AdmissionError("first_standing_invalid_attestation")
    c = evidence.statement
    expected = {"type": CUSTODY, "assertion": DECLARATION,
                "owner": row["owner"], "incumbent_genome": row["parent"],
                "incumbent_epoch": row["epoch"], "trust_revision": row["trust"],
                "custody_recovery_era": row["recovery"]}
    for k in ("study_protocol_id", "sources_sha256", "applicability_sha256"):
        if not _hex(c.get(k)):
            raise AdmissionError("first_standing_invalid_attestation")
        expected[k] = c[k]
    if (c.keys() != expected.keys() or any(type(c[k]) is not type(v) for k,v in expected.items())
            or c != expected or row["custody_sha256"] != digest([c, evidence.signature.hex()])):
        raise AdmissionError("first_standing_unbound_attestation")
    with store.transaction():
        authority = current_local_custodian(store)
        owner, parent = store.identity()["id"], store.genome()["genome_id"]
        missing = object()
        recovery = store.get("operational", METHOD_CUSTODY_RECOVERY_ERA, missing)
        if recovery is missing:
            era = None
        elif (type(recovery) is dict and recovery.keys() == {"era", "_local_experience"}
              and recovery["_local_experience"] is True and _official_recovery_era(recovery["era"])):
            era = recovery["era"]
        else:
            raise AdmissionError("first_standing_invalid_recovery")
        if (authority is None or
                (row["owner"], row["parent"], row["epoch"], row["trust"], row["recovery"]) !=
                (owner, parent, store.genome_pointer_epoch(owner, parent), authority.revision, era)):
            raise AdmissionError("first_standing_authority_changed")
        from cryptography.exceptions import InvalidSignature, UnsupportedAlgorithm
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        try:
            key = Ed25519PublicKey.from_public_bytes(authority.key)
            key.verify(signature, raw.encode())
            key.verify(evidence.signature, canonical(c).encode())
        except (InvalidSignature, UnsupportedAlgorithm, ValueError) as exc:
            raise AdmissionError("first_standing_untrusted_signatures") from exc
        if predecessor_sourcepack is None:
            checked = verified_alternate(store, row["seal"], approved_catalog, row["family"],
                                         row["initial_sourcepack"])
        else:
            from .first_method_alternate_split import _read_measured_followup
            excluded=None
            if own_measurement is not None:
                from .first_method_alternate import _observation
                from .prospective_method_admission import RESULT_PREFIX
                if (type(own_measurement) is not str or not own_measurement.startswith(RESULT_PREFIX)
                        or not _hex(own_measurement.removeprefix(RESULT_PREFIX))):
                    raise AdmissionError("first_standing_followup_invalid_measurement")
                observed=store.get("operational",own_measurement)
                if (_observation(own_measurement,observed) is None
                        or (observed["owner"],observed["evaluated_genome"],observed["intent_key"],
                            observed["intent_hash"],observed["plan_hash"]) != (
                            row["owner"],row["parent"],row["seal"],row["intent"],row["plan"])):
                    raise AdmissionError("first_standing_followup_invalid_measurement")
                excluded=digest(own_measurement)
            matched = _read_measured_followup(store,row["seal"],approved_catalog,row["family"],
                                              row["initial_sourcepack"],post_measurement=excluded)
            if (matched is None or matched.round_number!=row["round"]
                    or (matched.predecessor_decision, matched.predecessor_terminal_sha256) != predecessor
                    or (row["predecessor_decision"], row["predecessor_terminal_sha256"]) != predecessor):
                raise AdmissionError("first_standing_followup_predecessor_changed")
            checked = matched.alternate
        if (checked is None or type(checked.selection) is not Selection or
                (checked.decision_sha256, checked.selection.intent_hash, checked.selection.plan_hash) !=
                (row["decision"], row["intent"], row["plan"])):
            raise AdmissionError("first_standing_decision_changed")
        # Same key as legacy for identical private custody manifest/horizon.
        # Native exposure checks must still cover same data with new manifests.
        return checked.selection, CLAIM_PREFIX + digest([owner, c["sources_sha256"]]), row
