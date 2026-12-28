"""Private host primitive; no CLI, inbox registration, signature, or adoption.

The stopped-role host is responsible for approving the sealed assignment,
owning this Store and validating its native lease before calling. The result
is an unsigned, untrusted-to-the-learner projection for that host to attest.
"""
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import stat

from eva.dsl import validate
from eva.evolution import Evolution
from eva.kernel import canonical, digest
from eva.laboratory import EvaluationAdmissionChanged
from eva.learning import POLICY_SLOTS, Task

from daily_protected_adoption import Nomination
from daily_retention_vault import Vault


@dataclass(frozen=True)
class AssessmentBinding:
    trial: str
    owner: str
    parent: str
    epoch: int
    scope: str
    candidate: str
    baseline: str | None
    inventory: str
    retention: str  # evaluator-private commitment to prior regression records


def _private_role(evolution, evaluator_uid, learner_uid):
    if (type(evaluator_uid) is not int or type(learner_uid) is not int
            or min(evaluator_uid, learner_uid) <= 0 or evaluator_uid == learner_uid
            or not hasattr(os, "geteuid") or os.geteuid() != evaluator_uid
            or os.getuid() != evaluator_uid or evolution.lab.store is not evolution.store):
        raise PermissionError("daily_protected_role_required")
    store = evolution.store.path
    parent = store.parent
    scratch = Path(evolution.lab.scratch)
    if not scratch.is_absolute() or scratch.parent != parent:
        raise PermissionError("daily_protected_scratch_outside_store")
    stamps = []
    for path, kind in ((parent, stat.S_ISDIR), (store, stat.S_ISREG), (scratch, stat.S_ISDIR)):
        info = path.lstat()
        if (not kind(info.st_mode) or info.st_uid != evaluator_uid or info.st_mode & 0o077
                or (kind is stat.S_ISREG and info.st_nlink != 1)):
            raise PermissionError("daily_protected_storage_permissions")
        stamps.append((info.st_dev, info.st_ino))
    return tuple(stamps)


def _hex(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _retention_snapshot(store, state, vault):
    """Resolve only exact adopted capabilities against evaluator-owned evidence."""
    full = []
    resolved = {}
    for key in state["inherited_skill_ids"]:
        row = store.get("skills", key)
        ref = row.get("protected_regression_ref")
        if ref is None:
            full.append([key, row.get("regression_inputs"), row.get("regression_outputs")])
            continue
        if not _hex(ref) or type(vault) is not Vault or row.get("evaluation_results") != [ref]:
            raise PermissionError("daily_protected_retention_unavailable")
        prior = vault.get(ref)
        if (type(prior) is not dict or prior.keys() != {"owner", "task", "candidate", "inputs", "outputs"}
                or prior["owner"] != state["eva_id"] or prior["task"] != row["task"]
                or prior["candidate"] != digest(row["executable_representation"])
                or type(prior["inputs"]) is not list or type(prior["outputs"]) is not list
                or not 4 <= len(prior["inputs"]) == len(prior["outputs"]) <= 60):
            raise PermissionError("daily_protected_retention_mismatch")
        full.append([key, ref, prior])
        resolved[key] = (prior["inputs"], prior["outputs"])
    return digest(full), resolved


def retention_commitment(store, state, vault=None):
    """Private: never send a digest of the prior regression cases to Daily."""
    return _retention_snapshot(store, state, vault)[0]


async def assess(evolution, binding, task, program, *, baseline=None,
                 evaluator_uid, learner_uid, live, vault=None):
    """Use the existing lab and existing retention check, without exporting rows.

    `live(binding, task)` is the protected host's admissibility/closed-lease
    check against separately approved material; it must not consult learner
    assertions. A trial is single-use even on interruption or failed scoring.
    """
    if (type(evolution) is not Evolution or type(binding) is not AssessmentBinding
            or type(task) is not Task or not callable(live) or type(program) is not dict
            or baseline is not None and type(baseline) is not dict
            or not all(_hex(x) for x in (binding.trial, binding.parent, binding.scope,
                                         binding.candidate, binding.inventory, binding.retention))
            or binding.baseline is not None and not _hex(binding.baseline)
            or type(binding.epoch) is not int or binding.epoch < 0
            or type(binding.owner) is not str or not 1 <= len(binding.owner) <= 128):
        raise PermissionError("daily_protected_binding_invalid")
    store = evolution.store
    storage = _private_role(evolution, evaluator_uid, learner_uid)
    task.validate()
    # Compare received objects to the already frozen host commitments. Take
    # an independent canonical copy for all worker calls.
    frozen = json.loads(canonical({"task": {"key": task.key, "description": task.description,
        "training": task.training, "holdout": task.holdout,
        "input_type": task.input_type, "output_type": task.output_type},
        "program": program, "baseline": baseline}))
    task = Task(**frozen["task"])
    program, baseline = frozen["program"], frozen["baseline"]
    if (Nomination(task.key, task.description, task.input_type, task.output_type,
                   task.training, program).commitment != binding.scope
            or digest(program) != binding.candidate
            or (digest(baseline) if baseline is not None else None) != binding.baseline
            or (program.get("input_type"), program.get("output_type")) != (task.input_type, task.output_type)
            or baseline is not None and (baseline.get("input_type"), baseline.get("output_type"))
                                         != (task.input_type, task.output_type)):
        raise PermissionError("daily_protected_candidate_changed")

    state = store.genome()
    skills = evolution.inherited()
    frozen_task = digest(frozen["task"])
    private_retention, protected_rows = _retention_snapshot(store, state, vault)
    if private_retention != binding.retention:
        raise EvaluationAdmissionChanged("daily_protected_scope_changed")

    def check():
        if (_private_role(evolution, evaluator_uid, learner_uid) != storage
                or store.genome_pointer_epoch(binding.owner, binding.parent) != binding.epoch
                or state["genome_id"] != binding.parent
                or digest(evolution.inherited()) != binding.inventory
                or retention_commitment(store, state, vault) != binding.retention
                or live(binding, task) is not True
                or digest(vars(task)) != frozen_task):
            raise EvaluationAdmissionChanged("daily_protected_scope_changed")

    check()
    validate(program, skills)
    if baseline is not None:
        validate(baseline, skills)
    # The exposed trial id is opaque and host-issued. The preseal must enforce
    # corpus uniqueness across distinct ids; this function does not mint ids.
    key = "daily-protected-assessment:" + binding.trial
    with store.transaction():
        check()
        if store.get("operational", key):
            raise PermissionError("daily_protected_trial_consumed")
        store.put("operational", key, {"state": "started", "_local_experience": True})
    experiment, result = await evolution.lab.evaluate(
        program, task.holdout, skills, baseline, local_examples=True,
        independent_replay=True, policy=task.key in POLICY_SLOTS,
        archive_task=task.key, source_check=check, record_local=True)
    holdout_passed = result["passed"] is True
    from eva.learning.skill_identity import identifier as _skill_identifier
    retained = holdout_passed and await evolution._regression(
        state, skills, source_check=check,
        protected_rows=protected_rows,
        candidate={"skill_id": _skill_identifier(task.key, program),
                   "program": program})
    # The only learner-bound facts are the existing boolean gates and opaque
    # references. In particular, no label/output/hash of a single case leaves.
    projected = {"format": "eva-daily-protected-assessment/1", "trial": binding.trial,
        "scope": binding.scope, "owner": binding.owner, "parent": binding.parent,
        "epoch": binding.epoch, "candidate": binding.candidate, "baseline": binding.baseline,
        "inventory": binding.inventory, "experiment": experiment, "holdout_passed": holdout_passed,
        "prior_capabilities_preserved": retained is True,
        "decision": "passed" if retained is True else "rejected"}
    with store.transaction():
        check()
        store.put("operational", key, {"state": "complete", "receipt": projected,
                                       "task": task.key, "experiment_sha256": digest(result),
                                       "_local_experience": True})
    return projected


def committed_signable(evolution, binding, *, evaluator_uid, learner_uid, live, issued, expires, vault=None):
    """Return bytes only for a completed result in the protected store.

    A separate protected signer must sign DOMAIN + these bytes, using the
    deployed authority, only inside the native live closed-profile lease.
    This callable never consumes a learner-supplied summary or reads a key.
    """
    from eva.learning.daily_protected_receipt import COORDS, canonical_receipt

    if type(evolution) is not Evolution or type(binding) is not AssessmentBinding or not callable(live):
        raise PermissionError("daily_protected_publication_refused")
    store = evolution.store
    pin = _private_role(evolution, evaluator_uid, learner_uid)

    def check():
        return (live(binding) is True
                and _private_role(evolution, evaluator_uid, learner_uid) == pin
                and store.genome_pointer_epoch(binding.owner, binding.parent) == binding.epoch
                and digest(evolution.inherited()) == binding.inventory
                and retention_commitment(store, store.genome(), vault) == binding.retention)

    with store.transaction():
        if not check():
            raise PermissionError("daily_protected_publication_refused")
        record = store.get("operational", "daily-protected-assessment:" + binding.trial, {})
        if record.get("state") != "complete" or record.get("_local_experience") is not True:
            raise PermissionError("daily_protected_publication_incomplete")
        expected = {k: getattr(binding, k) for k in COORDS}
        raw = canonical_receipt(record["receipt"], expected, issued=issued, expires=expires)
        if not check():
            raise PermissionError("daily_protected_publication_refused")
        return raw


def archive_signed_retention(evolution, binding, raw, signature, *, vault, evaluator_uid,
                             learner_uid, live, pinned_public_key, now):
    """Persist before delivering a passing signed receipt; never returns cases."""
    from eva.learning.daily_protected_receipt import COORDS, verify

    if (type(vault) is not Vault or type(evolution) is not Evolution
            or type(binding) is not AssessmentBinding or not callable(live)):
        raise PermissionError("daily_protected_archive_refused")
    _private_role(evolution, evaluator_uid, learner_uid)
    expected = {k: getattr(binding, k) for k in COORDS}
    verified = verify(raw, signature, expected=expected, pinned_public_key=pinned_public_key, now=now)
    if verified["decision"] != "passed":
        raise PermissionError("daily_protected_archive_requires_pass")
    body = json.loads(raw)
    with evolution.store.transaction():
        still_signable = committed_signable(evolution, binding, evaluator_uid=evaluator_uid,
            learner_uid=learner_uid, live=live, issued=body["issued"], expires=body["expires"], vault=vault)
        if still_signable != raw:
            raise PermissionError("daily_protected_archive_receipt_changed")
        record = evolution.store.get("operational", "daily-protected-assessment:" + binding.trial)
        experiment = evolution.store.get("experiments", verified["experiment"])
        if (not experiment or digest(experiment) != record["experiment_sha256"]
                or experiment.get("_local_experience") is not True or experiment.get("passed") is not True
                or experiment.get("all_examples_matched") is not True
                or experiment.get("independent_replay") is not True or live(binding) is not True):
            raise PermissionError("daily_protected_archive_experiment_changed")
        vault.put(verified["receipt_sha256"], {"owner": binding.owner, "task": record["task"],
                    "candidate": binding.candidate, "inputs": experiment["inputs"],
                    "outputs": experiment["outputs"]})
    return verified["receipt_sha256"]


async def assess_and_seal(evolution, binding, task, program, *, baseline=None, vault,
                          evaluator_uid, learner_uid, admissible, closed, clock,
                          sign, pinned_public_key):
    """Protected host entry: no successful verdict leaves before durable archival.

    Native process admission, key configuration and corpus approval are supplied
    by the host, not by learner-controlled fields or this helper.
    """
    from eva.learning.daily_protected_receipt import COORDS, DOMAIN, verify

    if type(vault) is not Vault or not all(callable(f) for f in (admissible, closed, clock, sign)):
        raise PermissionError("daily_protected_host_unconfigured")
    access = {"evaluator_uid": evaluator_uid, "learner_uid": learner_uid, "vault": vault}
    frozen_task = digest(vars(task))

    def eligible(b, t):
        return closed(b) is True and digest(vars(t)) == frozen_task and admissible(b, t) is True

    def release(b):
        return eligible(b, task)

    result = await assess(evolution, binding, task, program, baseline=baseline, **access, live=eligible)
    issued = clock()
    raw = committed_signable(evolution, binding, **access, live=release,
                             issued=issued, expires=issued + 300)
    signature = sign(DOMAIN + raw)
    if result["decision"] == "passed":
        archive_signed_retention(evolution, binding, raw, signature, **access,
                                 live=release, pinned_public_key=pinned_public_key, now=clock())
    else:
        verify(raw, signature, expected={k: getattr(binding, k) for k in COORDS},
               pinned_public_key=pinned_public_key, now=clock())
    if release(binding) is not True or not issued <= clock() < issued + 300:
        raise PermissionError("daily_protected_publication_refused")
    return raw, signature


async def assess_transfer(evolution, binding, task, wire, *, approved_request, **host):
    """Join the outbound Daily record to an independently reserved trial.

    The approved request, binding, corpus, native lease, vault, and signing
    authority must come from the protected caller, not the wire.
    """
    from eva.learning.daily_nomination_transfer import decode, match_approved
    from eva.learning.daily_verdict_transfer import pack

    if not _hex(approved_request) or decode(wire)["request"] != approved_request:
        raise PermissionError("daily_nomination_request_mismatch")
    program = match_approved(wire, binding, task, evolution.inherited())
    raw, signature = await assess_and_seal(evolution, binding, task, program, **host)
    return pack(approved_request, raw, signature)
