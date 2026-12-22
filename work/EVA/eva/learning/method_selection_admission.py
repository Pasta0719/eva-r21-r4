"""Hosted composition of two independent checks: candidate identity and owner scope.

Only the trusted local-owner controller may create an approval. The ordinary
cognition thread can produce an intent, not a ticket or an evaluation result.
"""

import json
import math

from ..cognition import graph_runtime
from ..kernel import digest
from .method_selection_binding import BindingError, bind
from .shadow_admission import AdmissionError, SelectedPlan, ShadowAdmission


class MethodSelectionAdmission(ShadowAdmission):
    def __init__(self, app, intent_key, plan_hash):
        self._initialize_bound(app,bind(app.store,intent_key,plan_hash))

    def _initialize_bound(self, app, selection):
        super().__init__(app)
        self._selection = selection
        self._runtime = graph_runtime._runtime_token(app)

    def _live(self):
        with self._app.store.transaction():
            if not graph_runtime._runtime_admitted(self._app, self._runtime):
                raise AdmissionError("selected_method_background_epoch_changed")
            try:
                self._selection.materialize(self._app.store)
            except BindingError as exc:
                raise AdmissionError("selected_method_changed") from exc
            return digest([super()._live(), self._runtime, self._selection.intent_hash,
                           self._selection.plan_hash])

    def confirm_trusted_local_selection(self, selection, method_ids):
        with self._app.store.transaction():
            self._live()
            plan = self._selection.materialize(self._app.store)
            _, tasks, _, _, _ = self._prepare_selection(selection, method_ids)
            if any((task.input_type, task.output_type) != (plan["input_type"], plan["output_type"])
                   for task in tasks):
                raise AdmissionError("selected_method_incompatible_cohort")
            return super().confirm_trusted_local_selection(selection, method_ids)

    async def run(self, proof):
        return await self._run(proof, keep_local_observation=False)

    async def run_recorded(self, proof):
        """Remember the observation; this is not evidence authorizing adoption."""
        return await self._run(proof, keep_local_observation=True)

    async def run_replay(self, proof):
        """Measure the approved replay partition without changing source data."""
        return await self._run(proof, keep_local_observation=False, include_replay=True)

    async def run_paired(self, proof, *, wall_timeout_s=60):
        """Compare only the training nominations within a common outer limit."""
        if (type(wall_timeout_s) not in (int, float) or not math.isfinite(wall_timeout_s)
                or not 0 < wall_timeout_s <= 90):
            raise AdmissionError("nomination_assessment_wall_bound")
        return await self._run(proof, keep_local_observation=False, paired_wall=wall_timeout_s)

    async def run_paired_replay(self, proof, *, wall_timeout_s=60):
        """Replay the exact paired nominees; neither adopts nor refits them."""
        if (type(wall_timeout_s) not in (int, float) or not math.isfinite(wall_timeout_s)
                or not 0 < wall_timeout_s <= 90):
            raise AdmissionError("nomination_assessment_wall_bound")
        return await self._run(proof, keep_local_observation=False, include_replay=True,
                               paired_wall=wall_timeout_s)

    def _retain_prospective_observation(self, result, logical_protocol, *, study, witnesses, scope, reference_checks=()):
        """The existing read-only routes never remember or promote a result."""
        return None

    async def _run(self, proof, *, keep_local_observation, include_replay=False, paired_wall=None):
        internal = self._proof
        if internal is None or proof is not internal[0]:
            raise AdmissionError("shadow_requires_reproduced_local_reference")
        _, revision, view, plans, methods, protocol_id, witnesses, scope, verified = internal
        reference_wall = ()
        if paired_wall is not None:
            times = self._proof_reference_wall
            if times is None or times[0] is not internal:
                raise AdmissionError("selected_method_reference_cost_scope_changed")
            reference_wall = times[1]
        study, _, _ = self._recheck(revision, view, plans, methods, protocol_id, witnesses, scope)
        source_check = self._source_guard(revision, view, scope)

        async def measure():
            from .proposal_holdout_study import observe
            selected = self._selection.materialize(self._app.store)
            reader = None
            if include_replay:
                from .proposal_replay_measure import from_approved_scope
                cohort = [SelectedPlan(train, holdout, replay, json.loads(reference))
                          for train, holdout, replay, reference in plans]
                reader = from_approved_scope(self._app, cohort, methods, protocol_id,
                                             witnesses, scope, source_check)
            if paired_wall is not None:
                from .incumbent_comparator import compare_training_proposals
                from .paired_nomination_assessment import assess
                return await assess(self._app.store, study, selected, source_check=source_check,
                                    compare_training=compare_training_proposals, wall_timeout_s=paired_wall,
                                    replay_reader=reader,**({"witness":self._forward_assay}
                                        if getattr(self,"_forward_assay",None) is not None else {}))
            if reader is None:
                return await observe(self._app.store, study, selected, source_check=source_check)
            return await observe(self._app.store, study, selected, source_check=source_check,
                                 replay_reader=reader)

        protocol_version = "frozen-selected-method-replay/1" if include_replay else "frozen-selected-method/1"
        logical_protocol = digest([protocol_version, protocol_id,
                                   self._selection.intent_hash, self._selection.plan_hash])
        if paired_wall is not None:
            logical_protocol = digest(["frozen-selected-paired-nomination/1", logical_protocol, paired_wall])
        result = await self._owned(revision, view, lambda: self._consume("_proof", internal, revision),
                                   measure, source_check=source_check)
        with self._app.store.transaction():
            self._recheck(revision, view, plans, methods, protocol_id, witnesses, scope)
            source_check()
            if result.get("plan_sha256") != self._selection.plan_hash or result.get("study_protocol_id") != protocol_id:
                raise AdmissionError("selected_method_worker_receipt_changed")
            if paired_wall is not None:
                if len(result["results"]) != len(reference_wall):
                    raise AdmissionError("selected_method_reference_cost_scope_changed")
                for row, wall in zip(result["results"], reference_wall):
                    row["initial_reference_lab_wall_s"] = wall
            observation_ref = self._retain_prospective_observation(
                result, logical_protocol, study=study, witnesses=witnesses, scope=scope, reference_checks=verified)
            if keep_local_observation:
                from .method_observation_record import _record
                observation_ref = _record(self._app.store, result, logical_protocol,
                                          self._selection.plan_hash)
            summary = {"protocol_ref": logical_protocol, "reference_checks": len(verified),
                       "plan_hash": self._selection.plan_hash, "report": result,
                       "live_adoption_allowed": False}
            if observation_ref is not None:
                summary["local_observation_ref"] = observation_ref
            return summary
