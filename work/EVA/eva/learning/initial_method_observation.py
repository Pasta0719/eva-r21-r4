"""One authenticated, nonadopting observation on the ordinary idle path.

A genuine measured setback, if one occurs, is consumed by the existing
prospective reconsideration scheduler. The signer cannot select adoption,
create a review row, or supply an observation result.
"""
import asyncio
from dataclasses import dataclass
from hashlib import sha256
import json
import time

from eva.cognition import graph_runtime
from eva.kernel import canonical, digest
from . import composition_worker as backend
from .local_custodian_trust import current_local_custodian
from .method_lifecycle import _hex
from .method_selection_binding import bind
from .prospective_method_admission import ProspectiveMethodAdmission
from .shadow_admission import AdmissionError, SelectedPlan, Source, _bind_operator_cohort

WORKER = "initial_method_observation"
DOMAIN = "eva-initial-method-observation/1"
FIELDS = {"type", "owner", "parent", "epoch", "trust", "intent", "intent_sha256",
          "plan", "cohort_sha256", "sourcepack_sha256", "expires", "wall"}


@dataclass(frozen=True)
class ObservationGrant:
    statement_json: str
    signature: bytes
    groups_json: str
    cohort: object


def _grant(app, grant, runtime):
    if (type(grant) is not ObservationGrant or type(grant.statement_json) is not str
            or len(grant.statement_json) > 8192 or type(grant.signature) is not bytes
            or len(grant.signature) != 64 or type(grant.groups_json) is not str
            or not 1 <= len(grant.groups_json) <= 65536 or grant.cohort is None
            or not graph_runtime._runtime_admitted(app, runtime)):
        raise AdmissionError("initial_observation_scope_unavailable")
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    store = app.store
    with store.transaction():
        row = json.loads(grant.statement_json)
        authority = current_local_custodian(store)
        owner = store.identity()["id"]
        parent = store.genome()["genome_id"]
        if (type(row) is not dict or row.keys() != FIELDS or row["type"] != DOMAIN
                or canonical(row) != grant.statement_json or authority is None
                or (row["owner"], row["parent"], row["epoch"], row["trust"]) != (
                    owner, parent, store.genome_pointer_epoch(owner,parent), authority.revision)
                or type(row["epoch"]) is not int or type(row["expires"]) is not int
                or not time.time() < row["expires"] or type(row["wall"]) is not int
                or not 1 <= row["wall"] <= 90
                or not _hex(row["cohort_sha256"]) or not _hex(row["sourcepack_sha256"])
                or sha256(grant.groups_json.encode("utf-8")).hexdigest() != row["cohort_sha256"]):
            raise AdmissionError("initial_observation_scope_changed")
        try:
            Ed25519PublicKey.from_public_bytes(authority.key).verify(
                grant.signature, grant.statement_json.encode("utf-8"))
        except InvalidSignature as exc:
            raise AdmissionError("initial_observation_untrusted_grant") from exc
        selected = bind(store, row["intent"], row["plan"])
        if selected.intent_hash != row["intent_sha256"]:
            raise AdmissionError("initial_observation_intent_changed")
        # Do not reset one-shot attempts by re-signing the same cohort.
        key = "private-initial-method-observation:" + digest([owner, row["cohort_sha256"]])
        return key, row


def _cases(raw):
    data = json.loads(raw)
    if (type(data) is not dict or data.keys() != {"groups", "methods"}
            or canonical(data) != raw or type(data["groups"]) is not list
            or not 2 <= len(data["groups"]) <= 8 or type(data["methods"]) is not list
            or len(data["methods"]) > 16 or not all(_hex(x) for x in data["methods"])):
        raise AdmissionError("initial_observation_invalid_cases")
    groups = []
    for group in data["groups"]:
        if (type(group) is not dict or group.keys() != {"sources", "reference"}
                or type(group["sources"]) is not list or len(group["sources"]) != 3
                or any(type(pair) is not list or len(pair) != 2 or type(pair[0]) is not str
                       or not _hex(pair[1]) for pair in group["sources"])):
            raise AdmissionError("initial_observation_invalid_cases")
        groups.append(SelectedPlan(*(Source(*pair) for pair in group["sources"]), group["reference"]))
    return groups, tuple(data["methods"])


class _HostedObservation(ProspectiveMethodAdmission):
    def __init__(self, app, grant, runtime, key, row):
        super().__init__(app, row["intent"], row["plan"])
        self._authorization = grant, runtime, key
        self._worker = asyncio.current_task()

    def _allowed_activity_worker(self):
        return self._worker

    def _live(self):
        grant, runtime, key = self._authorization
        store = self._app.store
        with store.transaction():
            if (_grant(self._app, grant, runtime)[0] != key or
                    store.get("operational",key,{}).get("status") != "started"):
                raise AdmissionError("initial_observation_authority_lost")
            return digest([super()._live(), key])


def start(app, grant):
    if grant is None or not backend.native_probe_available() or getattr(app, "_initial_observation_blocked", False):
        return False
    runtime = graph_runtime._runtime_token(app)
    try:
        key, row = _grant(app, grant, runtime)
        if app.store.get("operational",key) is not None:
            return False
        groups, methods = _cases(grant.groups_json)
    except (OSError, ImportError, ValueError, TypeError, KeyError, AttributeError):
        return False
    app._activity_task(WORKER, _run(app,grant,runtime,key,row,groups,methods))
    return True


async def _run(app,grant,runtime,key,row,groups,methods):
    store = app.store

    def check():
        if _grant(app, grant, runtime) != (key, row) or store.get("operational",key) is not None:
            raise AdmissionError("initial_observation_stale_preflight")

    try:
        check()
        await backend.attest_native_worker(source_check=check)
        with store.transaction(), store.local_experience():
            check()
            store.put("operational",key,{"_local_experience":True,"kind":WORKER,"status":"started"})
    except (backend.WorkerFailure, ImportError, ValueError, OSError):
        app._initial_observation_blocked = True
        return
    status = "failed"
    observation_ref = None
    try:
        with _bind_operator_cohort(app, grant.cohort):
            gate = _HostedObservation(app,grant,runtime,key,row)
            ticket = gate.confirm_trusted_local_selection(groups, methods)
            result = await gate.run_paired_replay(await gate.prove(ticket), wall_timeout_s=row["wall"])
            if result.get("live_adoption_allowed") is not False or not result.get("local_observation_ref"):
                raise AdmissionError("initial_observation_missing_measured_result")
        observation_ref = digest(result["local_observation_ref"])
        status = "recorded"
    except asyncio.CancelledError:
        status = "interrupted"
        raise
    except (backend.WorkerFailure, ImportError, OSError, ValueError, TypeError, KeyError, AttributeError):
        pass
    finally:
        with store.transaction(), store.local_experience():
            if store.get("operational",key,{}).get("status") == "started":
                completion={"_local_experience":True,"kind":WORKER,"status":status}
                if status=="recorded":
                    completion["observation_ref"]=observation_ref
                store.put("operational",key,completion)
