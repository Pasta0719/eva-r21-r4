"""Replay measurement of existing owner-selected inputs, not promotion authority."""
from dataclasses import dataclass
import json
from time import perf_counter

from eva.dsl import typecheck
from eva.kernel import canonical, digest, uid
from eva.laboratory import evaluate_worker
from eva.laboratory.guarded_input import TransactionalInput
from eva.learning.method_outcomes import _run_checked
from eva.learning.shadow_admission import AdmissionError, SelectedPlan, _prepare, _read_explicit, _selected_metadata


@dataclass(frozen=True)
class ReplayReader:
    """A host-only accessor to a scope already approved by the owner gate.

    The existing live guard is required on every opening and transport; this
    object cannot mint or renew that authorization. Raw replay inputs/outputs
    are never part of the serializable diagnostic result.
    """
    _app: object
    _selector: tuple
    _methods: tuple
    _protocol_id: str
    _witnesses: tuple
    _scope: tuple
    source_check: TransactionalInput

    def read(self, study):
        if study.protocol_id != self._protocol_id:
            raise AdmissionError("shadow_replay_study_changed")
        selected = [SelectedPlan(a,b,c,json.loads(reference)) for a,b,c,reference in self._selector]
        with self.source_check.transaction():
            self.source_check()
            current, tasks, refs, witnesses, scope = _prepare(
                self._app, selected, self._methods, expected_scope=self._scope)
            if (current != study or witnesses != self._witnesses or scope != self._scope):
                raise AdmissionError("shadow_replay_study_changed")
            groups = []
            for item, task, ref in zip(selected, tasks, refs):
                split, file = _read_explicit(self._app, item.replay, "replay",
                                             _selected_metadata(self._app, item.replay))
                if (split["input_type"], split["output_type"]) != (task.input_type, task.output_type):
                    raise AdmissionError("shadow_replay_shape_changed")
                _, _, records = file
                if (not 1 <= len(records) <= 4 or any(
                        len(row) != 1 or not typecheck(row[0], task.input_type)
                        for row in records)):
                    raise AdmissionError("shadow_replay_not_input_only")
                groups.append((tuple(row[0] for row in records), ref))
            self.source_check()
            return tuple(groups)


def from_approved_scope(app, selected, method_ids, protocol_id, witnesses, scope, source_check):
    """Freeze the existing owner's proven scope; call inside the admission lease."""
    if not isinstance(source_check, TransactionalInput):
        raise AdmissionError("shadow_replay_requires_transactional_source")
    saved = tuple((item.training, item.holdout, item.replay, canonical(item.reference)) for item in selected)
    return ReplayReader(app, saved, tuple(method_ids), protocol_id, tuple(witnesses), tuple(scope), source_check)


async def _reference_outputs(lab, inputs, reference, source_check):
    # Reference proof covered independently provided train/holdout answers
    # before search. The replay has inputs only, so infer no labels from EVA:
    # run the owner's fixed typed reference twice, in separate lab workers.
    primary, = await evaluate_worker([reference], list(inputs), {}, lab.scratch, source_check=source_check)
    repeated, = await evaluate_worker([reference], list(inputs), {}, lab.scratch, source_check=source_check)
    source_check()
    expected = primary.get("outputs")
    if (primary != repeated or "error" in primary or type(expected) is not list or
            len(expected) != len(inputs) or
            not all(typecheck(value, reference["output_type"]) for value in expected)):
        raise AdmissionError("shadow_replay_reference_not_reproduced")
    # Per-run salt prevents revealing inputs or outputs through a short-domain
    # dictionary attack on the returned observation-only identifier.
    return list(zip(inputs, expected)), digest([uid(), reference, inputs, primary])


async def measure_group(lab, group, baseline, selected, baseline_skills, *, source_check, witness=None, group_index=None):
    if not isinstance(source_check, TransactionalInput):
        raise AdmissionError("shadow_replay_requires_transactional_source")
    inputs, reference = group
    started = perf_counter()
    cases, proof = await _reference_outputs(lab, inputs, reference, source_check)
    reference_wall = perf_counter() - started
    if witness is not None:
        with source_check.transaction():
            witness.replay_reference(group_index,proof,len(cases))
    arms, replay_cost = [], []
    for slot, program, skills in (("replay_incumbent",baseline,baseline_skills), ("replay_selected",selected,{})):
        started = perf_counter()
        if program is None:
            arms.append({"status": "no_candidate", "comparison_receipt": None, "exact_matches": None})
        else:
            arms.append(await _run_checked(lab, program, cases, skills, source_check=source_check,
                                          **({"witness":witness.phase(group_index,slot)} if witness else {})))
        replay_cost.append(perf_counter() - started)
    source_check()
    return {"scope": "owner_replay_reference_observation", "cases": len(cases),
            "target_basis": "reproduced_predeclared_reference_not_labelled_holdout",
            "reference_program_sha256": digest(reference), "reference_receipt": proof,
            "baseline": arms[0], "selected_plan": arms[1],
            "replay_host_wall_s": dict(zip(("incumbent", "selected"), replay_cost)),
            "shared_reference_host_wall_s": reference_wall}
