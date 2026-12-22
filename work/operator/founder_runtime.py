"""Ordinary disposable startup of an unqualified founder, never an evaluator."""
import asyncio
from pathlib import Path
import time

from deployment_material import _profile_pin
from eva.app import EVA
from eva.kernel import digest
from eva.learning.method_review_feedback import INTENT_KIND
from eva.learning.preview_model import restrict_model_before_start
from eva.learning.preview_start import _checked_path
from eva.perception.file_access import policy


def _register_seed_policy(app, raw):
    """Reuse trusted GUI-style registration; do not import labels as memories."""
    from dataclasses import asdict
    from deployment_material import _data_json
    from eva.learning import Task
    from eva.learning.teacher_dispatch import DATASET_KEY, RECIPE_TASK

    data = _data_json(raw)
    if (set(data) != {"key","description","input_type","output_type","training","holdout"}
            or (data["key"],data["input_type"],data["output_type"]) != (RECIPE_TASK,"nums","bool")
            or type(data["description"]) is not str or not 1<=len(data["description"])<=240
            or any(type(data[part]) is not list or not 4<=len(data[part])<=60
                   or any(type(pair) is not list or len(pair)!=2 or type(pair[1]) is not bool
                          for pair in data[part])
                   or {pair[1] for pair in data[part]}!={False,True}
                   for part in ("training","holdout"))):
        raise PermissionError("preview_founder_invalid_seed_policy")
    task = Task(**{**data,"description":"preview: independently supplied recipe-use policy"})
    task.validate()
    with app.store.transaction():
        previous = app.store.get("operational",DATASET_KEY)
        if previous and (previous.get("task_origin")!="explicit" or previous.get("task")!=asdict(task)):
            raise PermissionError("preview_founder_seed_policy_changed")
        if previous is None:
            app.evolution.register_task(task)



def _first_origin_available(store, allowed_documents):
    """Return bounded source-approved options, not an automatically chosen plan."""
    from eva.learning.method_lifecycle import _active
    from eva.learning.ordinary_setback_inventory import verified_inventory
    from eva.learning.recipe_origin import current_skill_origin
    from public_founder_material import admitted_public_family

    with store.transaction():
        genome = store.genome()
        skills = genome["inherited_skill_ids"]
        recipes = genome["improvement_method_ids"]
        if (_active(store,genome) is not None or not 1 <= len(skills) < 24
                or not all(current_skill_origin(store,key)[0] for key in skills)
                or not any(store.get("improvement_methods",key,{}).get("recipes") for key in recipes)):
            return ()
        rows = store.rows("operational",9,kind="private_completed_measured_candidate_set")
        if len(rows) > 8:
            return ()
        options = []
        for key, _ in rows:
            found = verified_inventory(store,key,approved_documents=allowed_documents)
            if found is not None:
                family = admitted_public_family(found["owner"],found["visible_training_sha256"])
                if family:
                    options.append((key,family))
        return tuple(options)


def _resume_observation(store, key, recorded, expected_sha256):
    """Accept only already-indexed source work from this observation slot."""
    if recorded.get("sha256") != expected_sha256:
        return False
    if recorded.get("status") == "complete":
        return True
    if recorded.get("status") != "read":
        return False
    from eva.perception.documents import indexed_stamp

    event = store.get("events", key, {})
    provenance = event.get("provenance") or {}
    if (recorded.get("id") != key or event.get("id") != key
            or event.get("event_type") != "source_observation"
            or event.get("status") != "pending" or event.get("source") != "file"
            or provenance.get("document_id") != key
            or provenance.get("private") is not True
            or provenance.get("local_document") is not True):
        return False
    indexed_stamp(store, recorded)
    return True


def _inference_progress(value, *, method=False):
    prefix="method_choice" if method else "think"
    retry=bool(value.get("adjustment"))
    if value.get("status")=="decoded":
        if not method:
            yield "think_finished"
        return
    if value.get("error")=="IncompleteGeneration":
        yield prefix+"_length"
    elif method:
        yield "method_choice_failed"
    elif value.get("error")=="PromptBudgetExceeded":
        yield "think_budget"
    elif value.get("failure_stage")=="response_validation":
        yield "think_validation"
    elif value.get("timeout_phase"):
        yield "think_timeout"
    elif value.get("status")=="failed":
        yield "think_unavailable"
    if retry:
        yield prefix+"_retry"


async def _start_founder(profile, manifest, expected_sources, *, seconds, seed_policy=None, progress=None, transport=None):
    """No authorization, candidate selection, policy or task creation here."""
    if type(seconds) is not int or not 10 <= seconds <= 720:
        raise ValueError("preview_founder_invalid_deadline")
    if (type(manifest) is not dict or set(manifest)!={"format","owner","files"}
            or manifest["format"]!="eva-preview-founder-sources/1"
            or type(manifest["owner"]) is not str or not manifest["owner"]):
        raise PermissionError("preview_founder_invalid_manifest")
    pinned = _profile_pin(profile,manifest["owner"])
    database, lab = _checked_path(pinned)
    app = EVA(database, lab, autonomous_research=True)
    report = progress if progress is not None else lambda code: None
    choosing = False
    if progress is not None:
        def observe_attempt(value):
            for code in _inference_progress(value,method=choosing):
                report(code)
        app.router._preview_attempt_reporter = observe_attempt
    activity = None
    try:
        restrict_model_before_start(app)
        if transport is not None:
            from eva.preview_model_transport import BACKEND, _FixedLAMQ
            from continuation_lamq import Transport
            if type(transport) is not Transport:
                raise PermissionError("preview_founder_unbound_relay")
            app.registry.transports={BACKEND:_FixedLAMQ(transport,token_utilities=True)}
        if transport is None and app.store.rows("operational",1,kind=INTENT_KIND):
            return False
        if seed_policy is not None:
            _register_seed_policy(app,seed_policy)
        admission = policy(app.store)
        allowed_documents = None
        if seed_policy is None and transport is None:
            from eva.learning.ordinary_setback import enable_founder_capture
            allowed_documents = {
                digest(["eva-preview-founder-observation/1",manifest["owner"],Path(source).name,wanted]): wanted
                for source, wanted in expected_sources
            }
            enable_founder_capture(app, pinned, allowed_documents)
        # The caller supplies verified immutable source coordinates, not arbitrary
        # host files. Reading still goes through the ordinary permission system.
        await app.start()
        report("reading_sources")
        for source, wanted in expected_sources:
            if policy(app.store) != admission:
                raise PermissionError("preview_founder_source_policy_changed")
            path = admission.local(Path(source),scope="manual")
            job = digest(["eva-preview-founder-observation/1",manifest["owner"],path.name,wanted])
            seen = app.store.get("observed_documents",job)
            if seen is not None:
                if not _resume_observation(app.store, job, seen, wanted):
                    raise PermissionError("preview_founder_previous_observation_unverified")
                continue
            await app.observe_file(path,job_id=job,expected_sha256=wanted)
        until=time.monotonic()+seconds
        while time.monotonic()<until:
            if _transfer_ready(app.store, independent_relay=transport is not None):
                report("evidence_ready")
                return True
            dispatch=app.store.get("operational","activity_dispatch",{})
            if dispatch.get("stage")=="learn" and "cognition_session" in app.workers:
                live=app.store.get("operational",dispatch.get("turn_id",""),{})
                decision=("learning_running" if (live.get("pending") or {}).get("running")
                          else "learning_selecting")
            elif "cognition_session" in app.workers:
                session_id=dispatch.get("turn_id")
                session=app.store.get("operational",session_id,{}) if session_id else {}
                decision="thinking" if session.get("inference_inflight") else "session_active"
            elif dispatch.get("decision")=="resource_wait":
                decision="waiting_for_resources"
            elif dispatch.get("decision") in {"waiting_for_human","waiting_for_internal_recovery"}:
                decision=dispatch["decision"]
            else:
                decision="waiting_for_model" if not app._local_think_ready() else "waiting_for_session_evidence"
            if decision!=activity:
                activity=decision
                report(decision)
            if allowed_documents is not None:
                from eva.learning.first_method_choice import consider
                for key, family in _first_origin_available(app.store,allowed_documents):
                    remaining = int(until-time.monotonic())
                    if remaining < 1:
                        break
                    choosing=True
                    try:
                        selected=await consider(app,key,allowed_documents,family,timeout=min(90,remaining))
                    finally:
                        choosing=False
                    if selected:
                        report("evidence_ready")
                        return True
            await asyncio.sleep(.3)
        report("evidence_not_observed")
        return False
    finally:
        await app.close()


def _transfer_ready(store, *, independent_relay):
    """A local proposal may stop Founder; it is never an approval or a selection."""
    if independent_relay:
        from eva.learning.research_submission import has_valid_local_submission
        return has_valid_local_submission(store)
    from method_handoff import preparation_coordinates
    return bool(preparation_coordinates(store)["items"])


async def run_founder(profile, source_root, pin, seconds, *, progress=None, transport=None):
    from deployment_material import _data_json, _file_bytes
    from eva.learning.method_lifecycle import _hex
    import os
    import re

    # Root lays out immutable designated files. Inside bwrap the validating
    # parent has already pinned the directory and the whole mount is read-only.
    cfg = _data_json(_file_bytes(source_root/"sources.json",uid=os.geteuid(),
                                 limit=32768,private=True))
    files=cfg.get("files")
    seed=cfg.get("seed_policy_sha256")
    manifest_version=cfg.get("format")
    if manifest_version=="eva-preview-founder-sources/2":
        if not _hex(seed) or set(cfg)!={"format","owner","files","seed_policy_sha256"}:
            raise PermissionError("preview_founder_source_manifest")
        seed_file={"recipe-policy.json"}
        normalized={k:cfg[k] for k in ("format","owner","files")}
        normalized["format"]="eva-preview-founder-sources/1"
    else:
        seed_file=set()
        normalized=cfg
    if (type(files) is not dict or not 1<=len(files)<=24
            or any(type(name) is not str or name in {"sources.json","recipe-policy.json"}
                   or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}\.(?:txt|csv|json)",name)
                   or not _hex(wanted) for name,wanted in files.items())
            or {x.name for x in source_root.iterdir()}!={"sources.json",*files,*seed_file}):
        raise PermissionError("preview_founder_source_manifest")
    mounted=_profile_pin(profile,cfg.get("owner"))
    if pin != {"root":list(mounted.root_id),"db":list(mounted.db_id)}:
        raise PermissionError("preview_founder_profile_pin_changed")
    # Hash and bound all files before starting any activity; observation checks
    # the expected digest again before parsing/indexing.
    from hashlib import sha256
    from tempfile import TemporaryDirectory

    # Ordinary read access rejects an aliased bind mount. Stage only these
    # checked bytes in this phase's private tmpfs; don't relax the read guard.
    with TemporaryDirectory(prefix="eva-founder-",dir="/tmp") as scratch:
        pending=[]
        for name,wanted in sorted(files.items()):
            raw=_file_bytes(source_root/name,uid=os.geteuid(),limit=65536,private=True)
            if sha256(raw).hexdigest()!=wanted:
                raise PermissionError("preview_founder_source_digest_changed")
            staged=Path(scratch)/name
            with staged.open("xb") as stream:
                stream.write(raw)
            staged.chmod(0o400)
            pending.append((staged,wanted))
        seed_policy=None
        if seed_file:
            seed_policy=_file_bytes(source_root/"recipe-policy.json",uid=os.geteuid(),limit=32000,private=True)
            if sha256(seed_policy).hexdigest()!=seed:
                raise PermissionError("preview_founder_seed_policy_digest_changed")
        diagnostics={"progress":progress} if progress is not None else {}
        if transport is not None:
            diagnostics["transport"]=transport
        return await _start_founder(profile,normalized,pending,seconds=seconds,
                                    seed_policy=seed_policy,**diagnostics)
