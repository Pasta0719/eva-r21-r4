"""Synthetic protected-side control derived from test_external_outcome_request.py.

This separately provisions a scope; it is not an ordinary-runtime enroller.
"""
import asyncio
from dataclasses import replace

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.dsl import node
from eva.kernel import canonical, digest, uid
from eva.learning.external_outcome_request import (prepare_external_request, reverify_external_request,
                                                   prepare_scoped_research_request)
from eva.learning.research_submission import _encode, WIRE
from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, ROLE
from eva.learning.independent_source_custody import Attestation, DECLARATION, DOMAIN, source_manifest_sha256
from eva.learning.local_custodian_trust import configure_trusted_local_custodian, trusted_local_verifier
from eva.learning.method_evaluation_exposure import KEY as EXPOSURE
from eva.learning.method_review_feedback import INTENT_KIND
from eva.learning.protected_outcome_inspection import EvaluatorScope
from eva.learning.qualified_method_admission import QualifiedMethodAdmission
from eva.learning.shadow_admission import SelectedPlan, _prepare
from eva.learning.typed_method_inheritance import SLOT
from test_method_outcomes import independent_fixtures, task
from test_recipe_grounding import local_app, task_policy
from test_shadow_admission import observed


def test_scoped_research_needs_real_existing_approval_and_exact_protected_pin(tmp_path):
    async def run():
        app=local_app(tmp_path)
        try:
            methods=[]
            for source in independent_fixtures()[0]:
                learned=await app.evolution.improve(source)
                assert learned["status"]=="adopted"
                methods.append(digest([source.features,learned["method"]]))
            app.evolution.register_task(task_policy(True))
            app.configure(background_reasoning=True)
            await app.tick(wait=True)
            widths=task("range-method-seed","nums","num",
                        [[i,i+(i%5+2),i-(i%4+2)] for i in range(50,74)],
                        [[i,i-(i%6+5),i+(i%7+5)] for i in range(80,88)],lambda xs:max(xs)-min(xs))
            await app.evolution.improve(widths)
            await app.tick(wait=True)
            [(intent_key,intent)]=app.store.rows("operational",kind=INTENT_KIND)
            plan=digest(intent["plans"][0])
            cohort=[]
            for group in range(2):
                spec={"format":"eva-observed-examples/1","schema":{"dataset":f"external-audit-fixture-{group}",
                      "context":"new synthetic typed evaluation","criterion":"independent list arithmetic",
                      "input_type":"nums","output_type":"num"}}
                docs=[]
                for split,offset,count in (("training",31000,6),("holdout",31300,4),("replay",31600,1)):
                    values=[[x/17,x-11,x+7,x/23] for x in range(offset+group*1000,offset+group*1000+count)]
                    cases=[[x] if split=="replay" else [x,sum(x)-(max(x) if group else 0)] for x in values]
                    docs.append(await observed(app,tmp_path,f"extern-{group}-{split}.json",{**spec,"split":split,"rows":cases}))
                xs=node("input","nums")
                formula=node("sum","num",xs)
                if group:
                    formula=node("sub","num",formula,node("max","num",xs))
                cohort.append(SelectedPlan(*docs,{"input_type":"nums","output_type":"num","ast":formula}))
            custodian=Ed25519PrivateKey.generate()
            public=custodian.public_key().public_bytes_raw()
            revision=configure_trusted_local_custodian(app.store,public)
            app_owner=app.store.identity()["id"]
            head=app.store.genome()["genome_id"]
            epoch=app.store.genome_pointer_epoch(app_owner,head)
            study, _, _, witnesses, scope=_prepare(app,cohort,methods)
            applicability=digest("fixture-only predeclared applicability")
            declaration={"type":DOMAIN,"assertion":DECLARATION,"owner":app_owner,"incumbent_genome":head,
                         "incumbent_epoch":epoch,"trust_revision":revision,"custody_recovery_era":None,
                         "study_protocol_id":study.protocol_id,"sources_sha256":source_manifest_sha256(scope,witnesses),
                         "applicability_sha256":applicability}
            custody_signature=custodian.sign(canonical(declaration).encode())
            gate=QualifiedMethodAdmission(app,intent_key,plan,check_independence=trusted_local_verifier(app.store))
            approval=gate.confirm_trusted_local_selection(cohort,methods,evidence=Attestation(declaration,custody_signature))
            policy=digest("external operator precommitted criterion fixture")
            # Independent fixture control uses the previously public static
            # precommit function, not a future outcome receipt or local finding.
            from eva.learning.method_assessment_policy import envelope
            expected_scope=EvaluatorScope(app_owner,head,epoch,None,revision,study.protocol_id,
                envelope(protocol_id=study.protocol_id,intent_hash=gate._selection.intent_hash,plan_hash=plan,
                         applicability_hash=applicability,wall_s=60),
                policy,plan,applicability,digest([declaration,public.hex(),custody_signature.hex()]))
            evaluator_public=Ed25519PrivateKey.generate().public_key().public_bytes_raw()
            authority=EvaluatorAuthority(evaluator_public,uid(),ROLE)
            def resolve(scope):
                assert app.store.db.in_transaction
                return authority if scope==expected_scope else None
            options=dict(operator_policy_sha256=policy,resolve_external_evaluator=resolve)
            before=app.store.db.serialize()
            request=prepare_external_request(gate,approval,operator_scope=expected_scope,**options)
            assert request and reverify_external_request(request,gate,approval,**options)
            raw=_encode(app_owner,head,epoch,intent["plans"][0],
                        "cognition-session:"+digest("synthetic session id"),
                        "cognition-stall:"+digest("synthetic local receipt id"),
                        digest("synthetic calculation id"))
            stamp=digest([WIRE,raw])
            def scoped(approve=approval, pin=stamp, wire=raw, scope=expected_scope):
                return prepare_scoped_research_request(wire,gate,approve,operator_scope=scope,
                                                       pinned_submission_sha256=pin,**options)
            assert scoped()==request
            assert scoped(approve=None) is None
            assert scoped(pin="") is None and scoped(pin=digest("other")) is None
            assert scoped(wire=raw.replace("cognition-stall:"+digest("synthetic local receipt id"),
                                           "cognition-stall:"+digest("new local id"))) is None
            assert scoped(scope=replace(expected_scope,pointer_epoch=epoch+1)) is None
            assert not reverify_external_request(replace(request,request_sha256=digest("changed")),gate,approval,**options)
            assert not prepare_external_request(gate,approval,operator_scope=replace(expected_scope,plan_sha256=digest("other")),**options)
            assert app.store.get("operational",EXPOSURE) is None and app.store.db.serialize()==before
            result=await gate.run_frozen(await gate.prove(approval))
            assert result["live_adoption_allowed"] is False
            assert app.store.genome()["genome_id"]==head and SLOT not in app.store.genome()
            [(qualification,record)]=app.store.rows("operational",kind="private_protected_method_qualification")
            assert record["live_adoption_allowed"] is False and record["measurement"]["promotion_authority"] is False
            # Never reopen the exposed cohort. Only request preparation can
            # be queried again, which rejects the already consumed approval.
            assert not reverify_external_request(request,gate,approval,**options)
            assert scoped() is None
            print({"study":study.protocol_id,"request":request.request_sha256,"qualification":qualification,
                   "finding":record["finding"],"spent":len(app.store.get("operational",EXPOSURE)["spent"]),
                   "exact":[(g["incumbent"]["exact_matches"],g["selected"]["exact_matches"])
                            for g in record["measurement"]["groups"]],
                   "method_installed":False,"independent_outcome_signed":False})
        finally:
            await app.close()
    asyncio.run(asyncio.wait_for(run(),90))
