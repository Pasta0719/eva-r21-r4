"""Protected first measurement leading to a real, nonauthorizing reconsideration."""
import asyncio
from contextlib import contextmanager
import os
import time

from deployment_material import _cohort, _data_json, _file_bytes, _profile_pin
from eva.app import EVA
from eva.kernel import canonical, digest
from eva.learning.initial_method_observation import ObservationGrant, WORKER
from eva.learning.method_lifecycle import _hex
from eva.learning.preview_start import _checked_path
from eva.learning.prospective_method_review import REVIEW_PREFIX


@contextmanager
def _load_initial(private, profile, *, phase_seconds):
    # Only protected evaluator launch calls this after the public/empty worker
    # and native stop checks. No signing key, later trial or ledger opened.
    row = _data_json(_file_bytes(private/"initial.json", uid=os.geteuid(),
                                limit=131072, private=True))
    if (set(row) != {"format","statement","signature","groups","seconds"}
            or row["format"]!="eva-preview-initial-observation/1"
            or type(row["statement"]) is not dict or type(row["groups"]) is not dict
            or type(row["seconds"]) is not int or not 1 <= row["seconds"] <= phase_seconds):
        raise ValueError("preview_invalid_initial_observation")
    statement = row["statement"]
    if (not _hex(statement.get("sourcepack_sha256")) or
            type(statement.get("owner")) is not str or not statement["owner"]):
        raise ValueError("preview_invalid_initial_scope")
    grant_signature = bytes.fromhex(row["signature"])
    if len(grant_signature) != 64:
        raise ValueError("preview_invalid_initial_grant_signature")
    with _cohort(private, statement["sourcepack_sha256"], filename="initial-cohort.sqlite") as source:
        grant = ObservationGrant(canonical(statement), grant_signature, canonical(row["groups"]), source)
        yield _profile_pin(profile, statement["owner"]), grant, row["seconds"]


async def _run_initial(pin, grant, seconds):
    db, lab = _checked_path(pin)
    app = EVA(db, lab, initial_method_observation=grant)
    try:
        from eva.cognition import graph_runtime
        from eva.learning.initial_method_observation import _grant, _cases, start
        from eva.learning.prospective_method_review import reconsider
        key, scope = _grant(app, grant, graph_runtime._runtime_token(app))
        _cases(grant.groups_json)
        if app.store.get("operational",key) is not None:
            raise PermissionError("preview_initial_trial_already_seen")
        if not start(app, grant):
            raise PermissionError("preview_initial_worker_refused")
        deadline = time.monotonic()+seconds
        while time.monotonic() < deadline:
            result = app.store.get("operational",key,{})
            if result.get("kind") == WORKER:
                if result["status"] in {"failed","interrupted"}:
                    raise RuntimeError("preview_initial_trial_not_measured")
                if result["status"] == "recorded":
                    reconsider(app.store, admitted=app._capture_method_cost_admission())
                    for origin, row in app.store.rows("operational",64,kind="private_prospective_method_observation"):
                        if (digest(origin) != result.get("observation_ref")
                                or (row.get("intent_hash"),row.get("plan_hash"))
                                    != (scope["intent_sha256"],scope["plan"])):
                            continue
                        review = app.store.get("operational",REVIEW_PREFIX+digest(origin),{})
                        if review.get("status")=="awaiting_fresh_independent_scope":
                            return True
            if getattr(app,"_initial_observation_blocked",False):
                raise PermissionError("preview_initial_worker_refused")
            await asyncio.sleep(.2)
        # Preserves recorded successes/failures; no forged "setback" to drive
        # the next phase if an initial observation found no real setback.
        return False
    finally:
        await app.close()


async def _run_first(profile, private, expected_pin, phase_seconds):
    """Protected first-origin launch; never call EVA.start() on evaluator data."""
    from first_origin_pilot import observe_signed_first
    from method_handoff import read_pending
    from public_founder_material import public_founder_catalog

    # Designated role owns the pinned DB. Derive candidate/family from the
    # closed origin, not from its wrapper, a model hash string or the cohort.
    pending = read_pending(profile, expected_pin, first_origin=True)
    if pending is None:
        raise PermissionError("preview_first_no_current_choice")
    source = _data_json(_file_bytes(private/"initial-first.json",uid=os.geteuid(),
                                   limit=131072,private=True))
    if (type(source) is not dict or source.keys()!={"format","statement","signature","groups"}
            or source["format"]!="eva-preview-first-observation/2"
            or type(source["statement"]) is not dict or type(source["groups"]) is not dict
            or type(source["signature"]) is not str or len(source["signature"])!=128):
        raise PermissionError("preview_first_invalid_wrapper")
    scope = source["statement"]
    if (scope.get("owner"),scope.get("seal"),scope.get("plan"),scope.get("intent"),
            scope.get("catalog"),scope.get("choice"),scope.get("family")) != (
            pending["owner"],pending["seal"],pending["plan_sha256"],pending["intent_sha256"],
            pending["catalog_sha256"],pending["choice_sha256"],pending["family"]):
        raise PermissionError("preview_first_wrapper_choice_mismatch")
    owner = pending["owner"]
    catalog = public_founder_catalog(owner)
    pin = _profile_pin(profile,owner)
    if {"root":list(pin.root_id),"db":list(pin.db_id)} != expected_pin:
        raise PermissionError("preview_first_stopped_pin_changed")
    db,lab = _checked_path(pin)
    app = EVA(db,lab)
    try:
        async with asyncio.timeout(phase_seconds):
            return await observe_signed_first(app,private_root=private,
                statement=canonical(scope),signature=bytes.fromhex(source["signature"]),
                groups=canonical(source["groups"]),approved_documents=catalog,
                verified_family=pending["family"],phase_seconds=phase_seconds)
    finally:
        await app.close()
