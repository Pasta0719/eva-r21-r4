"""Detached first-origin prospective preparation, not a signing authority.

The operator must already establish a stopped, pinned profile and an
independently authenticated readonly cohort. This entry does not launch,
reserve or alter any legacy StandingGrant.
"""
from dataclasses import dataclass
from types import SimpleNamespace

from eva.cognition.experience_learning import ExperienceLearning
from eva.kernel import canonical
from eva.laboratory.guarded_input import TransactionalInput
from eva.learning.independent_source_custody import DOMAIN, DECLARATION, source_manifest_sha256
from eva.learning.method_lifecycle import _hex
from eva.learning.method_selection_binding import Selection
from eva.learning.shadow_admission import _bind_operator_cohort
from eva.learning.initial_method_observation import _cases

from continuation_predecessor import Predecessor
from deployment_material import _ReadOnlyCohort
from enrollment_drafts import _scope_state
from first_origin_pilot import prepare_verified_alternate
from public_founder_material import public_founder_catalog


@dataclass(frozen=True)
class FirstScope:
    seal: str
    family: str
    initial_sourcepack: str
    trial_sourcepack: str
    decision_sha256: str
    applicability_sha256: str
    predecessor: Predecessor | None = None


def _check_first(first):
    if (type(first) is not FirstScope or first.family not in {"absolute_sum","absolute_median"}
            or not isinstance(first.seal,str)
            or not all(_hex(item) for item in (first.initial_sourcepack, first.trial_sourcepack,
                                              first.decision_sha256, first.applicability_sha256))
            or first.initial_sourcepack == first.trial_sourcepack
            or (first.predecessor is not None and (
                type(first.predecessor) is not Predecessor
                or type(first.predecessor.round_number) is not int
                or not 2 <= first.predecessor.round_number <= 64
                or not all(map(_hex,(first.predecessor.sourcepack,first.predecessor.decision,
                                     first.predecessor.terminal)))
                or first.predecessor.decision == first.decision_sha256
                or len({first.initial_sourcepack,first.trial_sourcepack,first.predecessor.sourcepack}) != 3))):
        raise PermissionError("preview_first_prospective_scope")


def prepare_first(app, groups, methods, *, first, custody, expected_scope=None):
    """Fixed shared preparation for prospective draft, ticket and later rechecks."""
    _check_first(first)
    if not isinstance(custody, TransactionalInput):
        raise PermissionError("preview_first_prospective_custody")
    catalog = public_founder_catalog(app.store.identity()["id"])
    followup = None
    if first.predecessor is not None:
        from eva.learning.first_method_alternate_split import verified_measured_followup
        followup = verified_measured_followup(app.store,first.seal,catalog,first.family,first.initial_sourcepack)
        if (followup is None or (followup.round_number,followup.predecessor_decision,
                followup.predecessor_terminal_sha256) != (
                first.predecessor.round_number,first.predecessor.decision,first.predecessor.terminal)):
            raise PermissionError("preview_followup_prospective_predecessor_changed")
    alternate, data = prepare_verified_alternate(app, groups, methods, seal=first.seal,
        approved_documents=catalog, family=first.family, initial_sourcepack=first.initial_sourcepack,
        trial_sourcepack=first.trial_sourcepack, decision_sha256=first.decision_sha256,
        custody=custody, expected_scope=expected_scope,followup_predecessor=followup)
    if type(alternate.selection) is not Selection:
        raise PermissionError("preview_first_prospective_selection")
    return alternate, data


def qualified_scope(origin, cohort, *, first, group_description, custody):
    """Draft the exact reusable independent-source attestation, without signing."""
    _check_first(first)
    if type(cohort) is not _ReadOnlyCohort or not isinstance(custody, TransactionalInput):
        raise PermissionError("preview_first_prospective_custody")
    groups, methods = _cases(canonical(group_description))
    view = SimpleNamespace(store=origin, experience_learning=SimpleNamespace(
        _examples=lambda group: ExperienceLearning._examples(None,group)))
    with custody.transaction(), origin.transaction():
        custody()
        owner,parent,epoch,custodian,era = _scope_state(origin)
        with _bind_operator_cohort(view,cohort):
            alternate,data = prepare_first(view,groups,methods,first=first,custody=custody)
        study, _, _, witnesses, scope = data
        statement = {"type":DOMAIN,"assertion":DECLARATION,"owner":owner,"incumbent_genome":parent,
                     "incumbent_epoch":epoch,"trust_revision":custodian.revision,"custody_recovery_era":era,
                     "study_protocol_id":study.protocol_id,"sources_sha256":source_manifest_sha256(scope,witnesses),
                     "applicability_sha256":first.applicability_sha256}
        custody()
        return alternate, data, statement
