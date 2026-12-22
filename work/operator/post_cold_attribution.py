"""Evaluator-only, exact cold-use training attribution; NOT full outcome ablation.

The caller must hold the existing checked stopped/pin/source lease and register
a new, preregistered one-shot ledger claim before this call. No evidence authorizes
or alters adoption, grants, inheritance, the actual cold profile or its runtime.
"""
from contextlib import closing
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import time

from eva.cognition import learning_origin
from eva.dsl import typecheck, validate
from eva.kernel import canonical, digest
from eva.laboratory import Laboratory
from eva.laboratory.guarded_input import TransactionalInput, bound_source
from eva.learning import Task, input_signature, proposal_methods
from eva.learning.incumbent_comparator import compare_training_proposals, _decision, SCOPE
from eva.learning.method_lifecycle import _hex
from eva.learning.method_outcomes import _equal
from eva.learning.preview_commit_corroboration import _ClosedReadStore
from eva.learning.proposal_replay_measure import measure_group
from eva.learning.typed_method_inheritance import METHOD, SLOT, SCOPE as METHOD_SCOPE
from eva.memory import Store
from evaluator_ledger import Ledger

_DOMAIN = "eva-post-cold-typed-training-attribution/1"
_METRIC = "paired_reproduced_blind_exact_nomination"
_PREFIX = "typed-method-acquisition:"


@dataclass(frozen=True)
class Precommit:
    owner: str
    origin_genome: str
    origin_pointer_epoch: int
    method_id: str
    plan_hash: str
    task_scope: str
    ordinary_task_hash: str
    blind_commitment: str
    expires: int
    wall_s: int


def ordinary_task_hash(task, public_replay):
    """Call under evaluator custody before exposure; this is not a public ID."""
    task.validate()
    if (type(public_replay) is not list or not 1 <= len(public_replay) <= 4
            or any(not typecheck(x, task.input_type) for x in public_replay)):
        raise ValueError("post_cold_invalid_ordinary_replay")
    inputs = [input_signature(x) for x, _ in task.training + task.holdout]
    replay = [input_signature(x) for x in public_replay]
    if len(set(replay)) != len(replay) or set(inputs).intersection(replay):
        raise ValueError("post_cold_ordinary_replay_overlaps")
    fields = (task.key, task.input_type, task.output_type, task.training, task.holdout, public_replay)
    return digest([_DOMAIN, "ordinary-task/1", fields])


def blind_commitment(inputs, reference, *, nonce):
    """Salt and material must stay evaluator-only until both nominees frozen."""
    if not _hex(nonce):
        raise ValueError("post_cold_invalid_blind_salt")
    return digest([_DOMAIN, "fresh-reference/1", nonce, inputs, reference])


def _readonly(store):
    return (type(store) is _ClosedReadStore
            and store.db.execute("PRAGMA query_only").fetchone()[0] == 1
            and store.db.execute("PRAGMA trusted_schema").fetchone()[0] == 0)


def _verify_use(after, task, precommit, event_id, experience_id):
    event = after.get("events", event_id, {})
    proof = after.get("operational", learning_origin.COMMIT + event_id, {})
    summary, reason = learning_origin.verify(after, event_id, event)
    # The existing checker runs its acquisition/lineage/worker validations
    # *before* this specific refusal. Never expose it to model ingestion again.
    if summary is not None or reason != "learning_event_already_handled_by_parent_session":
        raise PermissionError("post_cold_no_verified_ordinary_acquisition")
    session = proof.get("parent_session")
    exp = after.get("experience_learning", experience_id, {})
    origin = after.get("operational", session, {})
    if (type(session) is not str or not session.startswith("cognition-session:")
            or not origin or exp.get("origin_table") != "operational"
            or exp.get("origin_id") != session or exp.get("task") != task.key
            or exp.get("state") != "applied" or exp.get("evaluation_origin") != "own_attempt"
            or type(exp.get("result")) is not dict
            or digest(["typed-observed-task/1", task.key, exp.get("sources")]) != precommit.task_scope
            or exp.get("result") != origin.get("skill_application")):
        raise PermissionError("post_cold_task_not_chosen_and_used")
    candidate_id = proof["candidate"]
    candidate = after.get("evolution_candidates", candidate_id, {})
    typed = after.get("operational", _PREFIX + candidate_id, {})
    report = after.get("learning_results", proof["report"], {})
    measurement = after.get("experiments", proof["experiment"], {})
    seal = after.get("operational", "isolated-learning-check:" + proof["experiment"], {})
    program = candidate.get("proposed_structure")
    sk = after.get("skills", exp.get("skill_id"), {})
    if (report.get("typed_method_use") != _PREFIX + candidate_id
            or typed.get("_local_experience") is not True or typed.get("status") != "adopted"
            or typed.get("experiment") != proof["experiment"]
            or not (typed.get("method_id") == candidate.get("typed_method_id") == precommit.method_id)
            or not (typed.get("plan_sha256") == candidate.get("typed_plan_sha256") == precommit.plan_hash)
            or candidate.get("parent_genome_id") != precommit.origin_genome
            or typed.get("program_sha256") != digest(program)
            or seal.get("program_hash") != digest(program)
            or sk.get("task") != task.key or sk.get("executable_representation") != program
            or exp.get("result", {}).get("skill_id") != exp.get("skill_id")
            or canonical(sk.get("training_examples")) != canonical(task.training)
            or canonical(measurement.get("inputs")) != canonical([x for x, _ in task.holdout])
            or type(measurement.get("outputs")) is not list
            or len(measurement["outputs"]) != len(task.holdout)
            or not all(_equal(out, y) for out, (_, y) in zip(measurement["outputs"], task.holdout))):
        raise PermissionError("post_cold_native_use_mismatch")
    if (type(program) is not dict or
            (program.get("input_type"), program.get("output_type")) != (task.input_type, task.output_type)):
        raise PermissionError("post_cold_program_shape_mismatch")
    validate(program, {})
    return json.loads(canonical(program))


async def compare_post_cold_training(*, before, after, task, public_replay, precommit,
                                     selected_plan, event_id, experience_id, read_blind,
                                     source_check, ledger, coordinates):
    """Return a private diagnostic, never an admission verdict or matched full-pipeline claim.

    before/after must be actual immutable, stopped launcher views. source_check
    must prove both leases and the independently enrolled live authority,
    not just existence of files. It is rechecked at every native handoff.
    """
    if (not _readonly(before) or not _readonly(after) or before.db is after.db
            or type(task) is not Task or type(precommit) is not Precommit
            or type(source_check) is not TransactionalInput or type(ledger) is not Ledger
            or not callable(read_blind) or type(coordinates) is not tuple or len(coordinates) != 4
            or not all(_hex(s) for s in (*coordinates, precommit.origin_genome,
                precommit.method_id, precommit.plan_hash, precommit.task_scope,
                precommit.ordinary_task_hash, precommit.blind_commitment))
            or type(precommit.owner) is not str or not precommit.owner
            or type(precommit.origin_pointer_epoch) is not int or precommit.origin_pointer_epoch < 0
            or type(precommit.expires) is not int or not time() < precommit.expires
            or type(precommit.wall_s) is not int or not 1 <= precommit.wall_s <= 90
            or type(event_id) is not str or not 1 <= len(event_id) <= 100
            or type(experience_id) is not str or not 1 <= len(experience_id) <= 100
            or coordinates[1] != digest([_DOMAIN, asdict(precommit)])
            or coordinates[2] != precommit.blind_commitment):
        raise PermissionError("post_cold_protected_scope_required")
    if (not task.key.startswith("experience:") or digest(selected_plan) != precommit.plan_hash
            or ordinary_task_hash(task, public_replay) != precommit.ordinary_task_hash):
        raise PermissionError("post_cold_task_precommit_mismatch")
    proposal_methods._decode(selected_plan, proposal_methods.STAGE_ROLES)
    task = Task(**json.loads(canonical(asdict(task))))
    selected_plan = json.loads(canonical(selected_plan))
    public_replay = json.loads(canonical(public_replay))

    def current():
        if (source_check() is not True or time() >= precommit.expires
                or ledger.current(*coordinates) != coordinates):
            raise PermissionError("post_cold_authority_or_lineage_changed")
        features = before.genome().get(SLOT, {})
        installed = before.get("operational", METHOD + precommit.method_id, {})
        if (before.identity()["id"] != precommit.owner or after.identity()["id"] != precommit.owner
                or before.genome()["genome_id"] != precommit.origin_genome
                or before.genome_pointer_epoch(precommit.owner, precommit.origin_genome) != precommit.origin_pointer_epoch
                or features.get("method_id") != precommit.method_id or features.get("scope") != METHOD_SCOPE
                or installed.get("id") != precommit.method_id
                or digest(installed) != features.get("method_sha256")
                or digest(installed.get("plan")) != precommit.plan_hash):
            raise PermissionError("post_cold_authority_or_lineage_changed")

    guard = bound_source(current, source_check.transaction)
    with guard.transaction():
        guard()
        selected = _verify_use(after, task, precommit, event_id, experience_id)
        if not ledger.begin_measurement(*coordinates):
            raise PermissionError("post_cold_comparison_already_spent")
        view = Task(task.key, "", task.input_type, task.output_type, task.training, [])
        stamp, skills, *_ = _decision(before, view, False)
        guard()
    result = await compare_training_proposals(before, task, selected_plan,
                                             wall_timeout_s=precommit.wall_s, source_check=guard)
    with guard.transaction():
        guard()
        if (result.get("scope") != SCOPE or result.get("wall_timeout_s_per_arm") != precommit.wall_s
                or result.get("plan_sha256") != precommit.plan_hash
                or result.get("live_adoption_allowed") is not False
                or _decision(before, view, False)[0] != stamp
                or _verify_use(after, task, precommit, event_id, experience_id) != selected):
            raise PermissionError("post_cold_training_binding_changed")
        other = result["incumbent"]
        alternate = other["candidate"]
        response = {"scope": _DOMAIN, "metric": _METRIC, "status": "inconclusive",
                    "full_pipeline_counterfactual": False, "adoption_allowed": False}
        if other.get("recipe_grounding") == "supported":
            # Actual cold typed dispatch is impossible with a supported recipe.
            raise PermissionError("post_cold_training_not_same_ordinary_decision")
        if (result["selected"].get("status") != "nominated"
                or result["selected"]["candidate"] != selected):
            return {**response, "status": "actual_nomination_not_reproduced"}
        if other.get("status") != "nominated" or type(alternate) is not dict:
            return {**response, "status": "incumbent_nomination_unmeasured"}
        validate(alternate, skills)
        # Only after independent reproduction of the cold nominee and the
        # incumbent proposal; no measured results can select another nominee.
        private = read_blind()
        if (type(private) is not tuple or len(private) != 3
                or blind_commitment(private[0], private[1], nonce=private[2]) != precommit.blind_commitment):
            raise PermissionError("post_cold_precommitted_blind_material_changed")
        inputs, reference, _ = private
        if (type(inputs) is not list or not 2 <= len(inputs) <= 4
                or any(not typecheck(x, task.input_type) for x in inputs)
                or type(reference) is not dict
                or (reference.get("input_type"), reference.get("output_type")) != (task.input_type, task.output_type)):
            raise PermissionError("post_cold_blind_material_shape")
        public = {input_signature(x) for x, _ in task.training + task.holdout}
        public.update(map(input_signature, public_replay))
        hidden = {input_signature(x) for x in inputs}
        if len(hidden) != len(inputs) or public.intersection(hidden):
            raise PermissionError("post_cold_blind_overlap")
        validate(reference, {})
        inputs, reference = json.loads(canonical([inputs, reference]))
        guard()
    with TemporaryDirectory(prefix="eva-private-post-cold-") as tmp:
        root = Path(tmp)
        with closing(Store(root / "diagnostics.db")) as local:
            observation = await measure_group(Laboratory(local, root / "lab"), (inputs, reference),
                                              alternate, selected, skills, source_check=guard)
    with guard.transaction():
        guard()
        if _verify_use(after, task, precommit, event_id, experience_id) != selected:
            raise PermissionError("post_cold_use_changed")
    baseline, observed = observation["baseline"], observation["selected_plan"]
    # No sample labels, candidate program, reference file, raw report, per-case
    # verdict, exact counts or data hashes are returned by the adapter.
    if not (baseline.get("status") == observed.get("status") == "reproduced"):
        return response
    kept, previous = observed["exact_matches"], baseline["exact_matches"]
    status = ("paired_nomination_benefit" if kept > previous and kept == len(inputs) else
              "paired_nomination_tie" if kept == previous else
              "paired_nomination_loss" if kept < previous else "inconclusive")
    return {**response, "status": status}
