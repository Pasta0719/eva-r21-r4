"""A trusted inventory reader can offer one independently applicable method.

A signed history is not general permission to use a method. Every requested
training scope must have exactly one compatible independently committed leaf.
"""
from dataclasses import dataclass
import json

from eva.kernel import digest
from eva.laboratory.guarded_input import TransactionalInput, bound_source
from . import Task
from .composition_worker import MAX_TIMEOUT
from .typed_method_dispatch import (
    Applicability, DispatchRevoked, Offer, _input_view, _valid_ref, trusted_dispatch,
)
from .typed_method_inheritance import _Binding, InheritanceDenied
from .typed_method_inventory import _inspect_inventory


@dataclass(frozen=True)
class _TrustedInventoryStartup:
    trusted_installed_verifier: object
    verify_applicability: object

    def bind(self):
        if not all(map(callable,(self.trusted_installed_verifier,self.verify_applicability))):
            raise TypeError("typed_inventory_startup_requires_protected_verifiers")
        async def nominate(store, training_only, *, scope_ref, source_check, timeout_s=MAX_TIMEOUT):
            if type(source_check) is not TransactionalInput or not _valid_ref(scope_ref):
                raise ValueError("typed_inventory_scope_invalid")
            frozen_view=_input_view(training_only)
            view=Task(**json.loads(frozen_view))
            training_sha=digest(view.training)
            initial=None
            revoked=False

            def inspect():
                nonlocal initial,revoked
                if revoked:
                    raise DispatchRevoked("typed_inventory_source_revoked")
                try:
                    with source_check.transaction():
                        if source_check() is False:
                            raise DispatchRevoked("typed_inventory_source_refused")
                        inventory=_inspect_inventory(store,trusted_installed_verifier=self.trusted_installed_verifier)
                        if initial is None:
                            initial=inventory
                        elif inventory!=initial:
                            raise DispatchRevoked("typed_inventory_changed")
                        return inventory[1]
                except (InheritanceDenied, PermissionError, ValueError, DispatchRevoked) as exc:
                    revoked=True
                    raise DispatchRevoked("typed_inventory_source_revoked") from exc

            def materialize(member):
                matches=[m for m in inspect() if m==member]
                if len(matches)!=1:
                    raise DispatchRevoked("typed_inventory_member_changed")
                return json.loads(member.plan_json)

            def choice():
                nonlocal revoked
                found=[]
                try:
                    with source_check.transaction():
                        for m in inspect():
                            plan=json.loads(m.plan_json)
                            if (plan["input_type"],plan["output_type"])!=(view.input_type,view.output_type):
                                continue
                            binding=_Binding(m.seal.plan_hash,m.seal.applicability_sha256,m.method_id,
                                             lambda member=m:materialize(member))
                            app=self.verify_applicability(store,binding,Task(**json.loads(frozen_view)),scope_ref)
                            if app is None:
                                continue
                            if (type(app) is not Applicability or (app.method_id,app.plan_sha256,
                                app.method_applicability_sha256,app.task_scope_sha256,app.training_sha256)!=(
                                m.method_id,m.seal.plan_hash,m.seal.applicability_sha256,scope_ref,training_sha)
                                or not _valid_ref(app.applicability_witness_sha256)):
                                raise DispatchRevoked("typed_inventory_wrong_applicability")
                            found.append((binding,app))
                        if len(found)>1:
                            raise DispatchRevoked("typed_inventory_ambiguous_applicability")
                except (InheritanceDenied, PermissionError, ValueError, DispatchRevoked):
                    revoked=True
                    raise
                return found[0] if found else None

            picked=choice()
            if picked is None:
                return Offer("incumbent_no_proven_applicability")
            baseline_binding,baseline_proof=picked

            def alive():
                now=choice()
                if now is None or now[1]!=baseline_proof:
                    nonlocal revoked
                    revoked=True
                    raise DispatchRevoked("typed_inventory_selection_changed")
            def bind_selected(_store):
                alive()
                return baseline_binding

            def applicability(_store,_binding,_task,_ref):
                alive()
                return baseline_proof

            offer=await trusted_dispatch(bind_descendant=bind_selected,
                        verify_applicability=applicability)(store,view,scope_ref=scope_ref,
                        source_check=bound_source(alive,source_check.transaction),timeout_s=timeout_s)
            alive()
            return offer
        return nominate
