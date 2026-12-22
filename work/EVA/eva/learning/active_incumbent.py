"""Strict inherited-method baseline for a protected prospective comparison.

The trusted host supplies retained A authority and independent applicability.
This module neither opens evaluation labels nor compares, admits or installs B.
"""
from dataclasses import dataclass
import json

from eva.kernel import canonical, digest
from eva.laboratory.guarded_input import TransactionalInput, bound_source
from . import Task
from .composition_worker import MAX_TIMEOUT
from .typed_method_dispatch import (
    DispatchRevoked, Nomination, Offer, _TrustedStartup, _input_view, _valid_ref,
)
from .typed_method_inheritance import InheritanceDenied, _Binding


@dataclass(frozen=True)
class ActiveIncumbent:
    method_id: str
    plan_sha256: str
    applicability_sha256: str
    task_scope_sha256: str
    training_sha256: str
    status: str
    nominee: Nomination | None = None


async def nominate_active_incumbent(store, training_only, *, startup, method_id,
                                    plan_sha256, scope_ref, source_check, timeout_s):
    """Use A's actual isolated proposer and fail closed on invalid authority.

    The caller must precommit A's identity and scope independently, preserve
    resource parity for B, and bind this provenance to its signed comparison.
    An authenticated shape incompatibility, a scope miss, and a completed
    no-candidate result differ from missing/revoked custody or time exhaustion.
    No proven applicability leaves an ACTIVE-A comparison incomplete; callers
    must not substitute the ordinary baseline or count it as a measured loss.
    The timeout is a safety bound, not evidence that A and B had equal resources.
    """
    if (type(startup) is not _TrustedStartup or type(source_check) is not TransactionalInput
            or not all(map(_valid_ref,(method_id,plan_sha256,scope_ref)))
            or type(timeout_s) not in (int,float) or not 0<timeout_s<=MAX_TIMEOUT):
        raise ValueError("active_incumbent_requires_protected_binding")
    train_json = _input_view(training_only)
    view = Task(**json.loads(train_json))
    denied=False
    evidence=None

    def current():
        nonlocal denied,evidence
        if denied:
            raise DispatchRevoked("active_incumbent_revoked")
        try:
            with source_check.transaction():
                if source_check() is False:
                    raise DispatchRevoked("active_incumbent_source_refused")
                active=startup.installed_proof.bind_descendant(store)
                if (type(active) is not _Binding or
                        (active.method_id,active.plan_hash)!=(method_id,plan_sha256)):
                    raise DispatchRevoked("active_incumbent_identity_changed")
                active.materialize()
                now=(active.method_id,active.plan_hash,active.applicability_sha256)
                if evidence is not None and now!=evidence:
                    raise DispatchRevoked("active_incumbent_authority_changed")
                evidence=now
        except (DispatchRevoked,InheritanceDenied,PermissionError,ValueError) as exc:
            denied=True
            raise DispatchRevoked("active_incumbent_authority_refused") from exc

    current()
    guard=bound_source(current,source_check.transaction)
    result=await startup.bind()(store,view,scope_ref=scope_ref,source_check=guard,timeout_s=timeout_s)
    current()
    if type(result) is not Offer or result.status not in {
            "typed_training_nomination","incumbent_incompatible_shape",
            "incumbent_no_proven_applicability","incumbent_typed_training_abstained"}:
        raise DispatchRevoked("active_incumbent_baseline_not_measured")
    if result.status=="typed_training_nomination":
        n=result.nomination
        if (type(n) is not Nomination or (n.method_id,n.plan_sha256)!=(method_id,plan_sha256)
                or digest(n.materialize())!=n.candidate_sha256):
            raise DispatchRevoked("active_incumbent_nomination_changed")
    elif result.nomination is not None:
        raise DispatchRevoked("active_incumbent_invalid_abstention")
    return ActiveIncumbent(*evidence,scope_ref,digest(view.training),result.status,result.nomination)
