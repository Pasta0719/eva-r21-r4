"""Read-only bridge from a measured ordinary setback to legacy comparison inputs.

An origin binding does not grant execution, signing, publication or adoption.
Only the independent host can supply authenticated custody and the private cohort.
"""
from dataclasses import dataclass
import json

from ..kernel import canonical, digest
from ..laboratory.guarded_input import TransactionalInput
from . import input_signature
from .method_lifecycle import _active, _hex, visible_training_fingerprint
from .ordinary_setback_inventory import verified_inventory
from .shadow_admission import _cohort_store, _cohort_transaction, _prepare_examples_locked
from .method_outcomes import freeze


@dataclass(frozen=True)
class FirstMethodOrigin:
    seal: str
    plan_hash: str
    owner: str
    parent: str
    epoch: int
    catalog_hash: str
    inventory_hash: str
    training_hash: str
    plan_json: str

    @property
    def intent_hash(self):
        return digest(["eva-first-method-origin/1", self.seal,
                       self.owner, self.parent, self.epoch, self.catalog_hash,
                       self.inventory_hash, self.training_hash])

    def materialize(self, store, approved_documents):
        if bind(store, self.seal, self.plan_hash, approved_documents) != self:
            raise PermissionError("first_method_origin_changed")
        return json.loads(self.plan_json)


def bind(store, seal, plan_hash, approved_documents):
    if not _hex(plan_hash):
        raise ValueError("first_method_invalid_plan_identifier")
    with store.transaction():
        origin = verified_inventory(store, seal, approved_documents=approved_documents)
        if origin is None or _active(store, store.genome()) is not None:
            raise PermissionError("first_method_origin_not_eligible")
        plans = [plan for plan in origin["plans"] if digest(plan) == plan_hash]
        if len(plans) != 1:
            raise PermissionError("first_method_plan_not_in_measured_inventory")
        return FirstMethodOrigin(seal, plan_hash, origin["owner"], origin["parent"],
                                 origin["epoch"], digest(approved_documents),
                                 origin["plan_inventory_sha256"],
                                 origin["visible_training_sha256"], canonical(plans[0]))


def prepare(app, binding, selection, method_ids, *, approved_documents,
            measured_training, custody, known_prior_inputs=None, expected_scope=None,
            required_partition=None):
    """Prepare unchanged legacy Study, retaining custody and origin independently."""
    if (type(binding) is not FirstMethodOrigin or
            not isinstance(custody, TransactionalInput) or _cohort_store(app) is app.store):
        raise PermissionError("first_method_independent_custody_required")
    with custody.transaction(), _cohort_transaction(app):
        custody()
        plan = binding.materialize(app.store, approved_documents)
        input_type, output_type = plan["input_type"], plan["output_type"]
        if (visible_training_fingerprint(input_type,output_type,measured_training)
                != binding.training_hash):
            raise PermissionError("first_method_measured_training_changed")
        excluded = {input_type: {input_signature(x) for x, _ in measured_training}}
        if known_prior_inputs is not None:
            excluded[input_type].update(known_prior_inputs)
        tasks, references, witnesses, scope = _prepare_examples_locked(
            app, selection, expected_scope=expected_scope, excluded_inputs=excluded,
            required_partition=required_partition)
        if any((task.input_type, task.output_type) != (plan["input_type"], plan["output_type"])
               for task in tasks):
            raise PermissionError("first_method_comparison_type_mismatch")
        study = freeze(app.store, tasks, method_ids)
        custody()
        binding.materialize(app.store, approved_documents)
        return study, tasks, references, witnesses, scope
