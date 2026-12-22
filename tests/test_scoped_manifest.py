"""Synthetic protected-side control derived from test_external_outcome_request.py.

This separately provisions a scope; it is not an ordinary-runtime enroller.
"""
import asyncio
import json
from contextlib import ExitStack, closing
from dataclasses import replace
import sqlite3

import pytest

from evaluator_ledger import Ledger
from eva.learning.forward_assay_witness import _OutcomeIntake, _ScopedResearchOrigin, run_forward_assay
from eva.learning.shadow_admission import AdmissionError

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.dsl import node
from eva.kernel import canonical, digest, uid
from eva.learning.external_outcome_request import (prepare_external_request, reverify_external_request,
                                                   prepare_scoped_research_request, bind_scoped_research_inspection,
                                                   scoped_research_manifest)
from eva.learning.research_submission import _encode, WIRE
from eva.learning.independent_method_outcome_receipt import EvaluatorAuthority, ROLE
from eva.learning.independent_source_custody import Attestation, DECLARATION, DOMAIN, source_manifest_sha256
from eva.learning.local_custodian_trust import configure_trusted_local_custodian, trusted_local_verifier
from eva.learning.method_evaluation_exposure import KEY as EXPOSURE
from eva.learning.method_review_feedback import INTENT_KIND
from eva.learning.protected_outcome_inspection import EvaluatorScope
from eva.learning.qualified_method_admission import QualifiedMethodAdmission
from eva.learning.shadow_admission import SelectedPlan, _bind_operator_cohort, _prepare
from eva.learning.typed_method_inheritance import SLOT
from test_method_outcomes import independent_fixtures, task
from test_recipe_grounding import local_app, task_policy
from test_shadow_admission import observed


@pytest.mark.parametrize("ordinary", [False, True])
def test_scoped_research_needs_real_existing_approval_and_exact_protected_pin(tmp_path,ordinary,monkeypatch):
    async def run():
        if ordinary:
            from eva.app import EVA
            app=EVA(tmp_path/"reviewed.sqlite",tmp_path/"lab",autonomous_research=True)
            app.configure(background_reasoning=False,initiative=False,semantic_memory=False)
            app.resources.pressure=lambda *_:.1
        else:
            app=local_app(tmp_path)
        backend=None
        protected_writer=None
        with ExitStack() as protected:
            try:
                methods=[]
                for source in independent_fixtures()[0]:
                    learned=await app.evolution.improve(source)
                    assert learned["status"]=="adopted"
                    methods.append(digest([source.features,learned["method"]]))
                if ordinary:
                    from eva.learning import research_submission as h
                    from test_cognition_session import assessment, import_file
                    from test_inquiry_phases import server
                    from test_prompt_budget import attach

                    touched=[]
                    def answer(req):
                        packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
                        if packet.get("cognition_stage")=="calculate":
                            [ref]=[v["id"] for v in packet["variables"] if v["id"].endswith(".series")]
                            touched.append("plan")
                            return server({"steps":[{"op":"map/abs","args":[ref]},{"op":"median","args":["@1"]}],
                                           "baseline_steps":[{"op":"reverse","args":[ref]},{"op":"map/abs","args":["@1"]},
                                                             {"op":"sort","args":["@2"]},{"op":"median","args":["@3"]}]})
                        if any(r.get("paired_research") for r in packet.get("recent_outcomes",[])):
                            return server(assessment("finish"))
                        return server(assessment("calculate",calculation_goal="Compare two methods over observed sensor readings"))
                    backend=attach(app,answer,maximum=6144)
                    app.resources.pressure=lambda *_:.1
                    await import_file(app,tmp_path,"sensor-readings.json",json.dumps({"series":[2,4,6]}))
                    app.configure(background_reasoning=True)
                    for _ in range(7):
                        await app.tick(wait=True)
                        if app.store.rows("operational",1,kind=h.KIND):
                            break
                    assert touched==["plan"]
                    [(intent_key,_)]=app.store.rows("operational",2,kind=h.KIND)
                    genuine=h.read_pending(app.store,intent_key)
                    plan=digest(h.decode(genuine)["plan"])
                else:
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
                if ordinary:
                    isolated=tmp_path/"evaluator-fixture"
                    isolated.mkdir()
                    protected_writer=local_app(isolated,database="cohort.sqlite")
                for group in range(2):
                    spec={"format":"eva-observed-examples/1","schema":{"dataset":f"external-audit-fixture-{group}",
                          "context":"new synthetic typed evaluation","criterion":"independent list arithmetic",
                          "input_type":"nums","output_type":"num"}}
                    docs=[]
                    for split,offset,count in (("training",31000,6),("holdout",31300,4),("replay",31600,1)):
                        values=[[x/17,x-11,x+7,x/23] for x in range(offset+group*1000,offset+group*1000+count)]
                        cases=[[x] if split=="replay" else [x,sum(x)-(max(x) if group else 0)] for x in values]
                        docs.append(await observed(protected_writer if ordinary else app,
                            isolated if ordinary else tmp_path,f"extern-{group}-{split}.json",
                            {**spec,"split":split,"rows":cases}))
                    xs=node("input","nums")
                    formula=node("sum","num",xs)
                    if group:
                        formula=node("sub","num",formula,node("max","num",xs))
                    cohort.append(SelectedPlan(*docs,{"input_type":"nums","output_type":"num","ast":formula}))
                if ordinary:
                    # Same measured operand with another numeric encoding,
                    # used in another file and partition. No labels from this
                    # negative control reach a worker or the modeling DB.
                    overlap = await observed(protected_writer,isolated,"overlap-holdout.json",
                        {**spec,"split":"holdout","rows":[[[2.0,4.0,6.0],6],
                          *[[[x,x+1,x+4],2*x+1] for x in range(36000,36003)]]})
                    from deployment_material import _ReadOnlyCohort
                    path=protected_writer.store.path
                    await protected_writer.close()
                    conn=protected.enter_context(closing(sqlite3.connect(path.as_uri()+"?mode=ro&immutable=1",uri=True)))
                    conn.row_factory=sqlite3.Row
                    conn.execute("PRAGMA trusted_schema=OFF")
                    conn.execute("PRAGMA query_only=ON")
                    private_cohort=_ReadOnlyCohort(conn)
                    protected.enter_context(_bind_operator_cohort(app,private_cohort))
                    assert not any(app.store.get("observed_documents",part.observation)
                                   for group in cohort for part in (group.training,group.holdout,group.replay))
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
                if ordinary:
                    from enrollment_drafts import _unsigned_research_custody
                    from eva.learning.preview_commit_corroboration import _ClosedReadStore

                    def groups_description(items):
                        return {"groups":[{"sources":[[source.observation,source.sha256] for source in
                                 (item.training,item.holdout,item.replay)],"reference":item.reference}
                                 for item in items],"methods":methods}
                    snapshot=tmp_path/"ordinary-draft.sqlite"
                    snapshot.write_bytes(app.store.db.serialize())
                    db=protected.enter_context(closing(sqlite3.connect(snapshot.as_uri()+"?mode=ro&immutable=1",uri=True)))
                    db.row_factory=sqlite3.Row
                    db.execute("PRAGMA trusted_schema=OFF")
                    db.execute("PRAGMA query_only=ON")
                    stopped=_ClosedReadStore(db)
                    opts=dict(submission_key=intent_key,pinned_submission_sha256=digest([WIRE,genuine]),
                              plan_hash=plan,applicability_sha256=applicability)
                    assert _unsigned_research_custody(stopped,private_cohort,
                            group_description=groups_description(cohort),**opts)==declaration
                    with pytest.raises(AdmissionError,match="shadow_known_ordinary_research_input"):
                        _unsigned_research_custody(stopped,private_cohort,
                            group_description=groups_description([cohort[0],replace(cohort[1],holdout=overlap)]),**opts)
                    assert stopped.get("operational",EXPOSURE) is None
                custody_signature=custodian.sign(canonical(declaration).encode())
                verifier=trusted_local_verifier(app.store)
                gate=(QualifiedMethodAdmission.from_reviewed_research(app,intent_key,plan,
                        pinned_submission_sha256=digest([WIRE,genuine]),check_independence=verifier)
                      if ordinary else QualifiedMethodAdmission(app,intent_key,plan,check_independence=verifier))
                if ordinary:
                    # Exact same local exposure must not qualify as fresh, even
                    # when the protected test files were indexed independently.
                    bad_cohort = [cohort[0],replace(cohort[1],holdout=overlap)]
                    with pytest.raises(AdmissionError,match="shadow_known_ordinary_research_input"):
                        gate.confirm_trusted_local_selection(bad_cohort,methods,evidence=None)
                    assert app.store.get("operational",EXPOSURE) is None
                    assert gate._approval is None
                    local_receipt=h.decode(genuine)["local_observation"]
                    proof=app.store.get("operational",local_receipt)
                    app.store.put("operational",local_receipt,{**proof,"research_inputs":[digest("unrelated")]})
                    assert h.read_pending(app.store,intent_key) is None
                    app.store.put("operational",local_receipt,proof)
                    assert h.read_pending(app.store,intent_key)==genuine
                approval=gate.confirm_trusted_local_selection(cohort,methods,evidence=Attestation(declaration,custody_signature))
                policy=digest("external operator precommitted criterion fixture")
                # Independent fixture control uses the previously public static
                # precommit function, not a future outcome receipt or local finding.
                from eva.learning.method_assessment_policy import envelope
                expected_scope=EvaluatorScope(app_owner,head,epoch,None,revision,study.protocol_id,
                    envelope(protocol_id=study.protocol_id,intent_hash=gate._selection.intent_hash,plan_hash=plan,
                             applicability_hash=applicability,wall_s=60),
                    policy,plan,applicability,digest([declaration,public.hex(),custody_signature.hex()]))
                evaluator_key=Ed25519PrivateKey.generate()
                evaluator_public=evaluator_key.public_key().public_bytes_raw()
                authority=EvaluatorAuthority(evaluator_public,uid(),ROLE)
                def resolve(scope):
                    assert app.store.db.in_transaction
                    return authority if scope==expected_scope else None
                options=dict(operator_policy_sha256=policy,resolve_external_evaluator=resolve)
                before=app.store.db.serialize()
                request=prepare_external_request(gate,approval,operator_scope=expected_scope,**options)
                assert request and reverify_external_request(request,gate,approval,**options)
                raw=genuine if ordinary else _encode(app_owner,head,epoch,intent["plans"][0],
                            "cognition-session:"+digest("synthetic session id"),
                            "cognition-stall:"+digest("synthetic local receipt id"),
                            digest("synthetic calculation id"))
                stamp=digest([WIRE,raw])
                def scoped(approve=approval, pin=stamp, wire=raw, scope=expected_scope):
                    return prepare_scoped_research_request(wire,gate,approve,operator_scope=scope,
                                                           pinned_submission_sha256=pin,**options)
                assert scoped()==request
                base=digest("independently frozen comparison manifest")
                manifest=scoped_research_manifest(request,pinned_submission_sha256=stamp,comparison_manifest_sha256=base)
                if ordinary:
                    from enrollment_drafts import _unsigned_research_request

                    def draft(attestation, evaluator=authority, **overrides):
                        selection=dict(opts,group_description=groups_description(cohort))
                        selection.update(overrides)
                        return _unsigned_research_request(stopped,private_cohort,
                            attestation=attestation,evaluator=evaluator,policy_sha256=policy,
                            independent_comparison_sha256=base,**selection)
                    attested=Attestation(declaration,custody_signature)
                    assert draft(attested)==(request,manifest)
                    with pytest.raises(PermissionError,match="distinct_current_authority"):
                        draft(attested,EvaluatorAuthority(public,uid(),ROLE))
                    with pytest.raises(PermissionError,match="invalid_independent_attestation"):
                        draft(Attestation(declaration,bytes(64)))
                    assert stopped.get("operational",EXPOSURE) is None

                    # Actual protected command parser, real immutable evidence
                    # and signature check. The sole replacement here is WSL
                    # mount/stop-port transport on the cloud test host.
                    from contextlib import contextmanager
                    from dataclasses import asdict
                    from types import SimpleNamespace
                    import enrollment_entry as entry
                    from pathlib import Path
                    directory=Path(tmp_path)/"research-gate-command"
                    directory.mkdir(mode=0o700)
                    monkeypatch.setattr(entry,"_DRAFTS",directory)
                    lease={k:1 for k in ("profile_dev","profile_ino","database_dev","database_ino")}
                    service=SimpleNamespace(stopped=lambda:lease)
                    expected_cohort=digest("the separately held test cohort file")
                    @contextmanager
                    def prechecked(pin, **kwargs):
                        assert pin.owner==app_owner and kwargs["clean_stopped"]()
                        assert kwargs["initial"] is False and kwargs["cohort_sha256"]==expected_cohort
                        yield stopped,private_cohort
                    monkeypatch.setattr(entry,"_protected_draft_inputs",prechecked)
                    fields={**opts,"format":entry._RESEARCH_FORMAT,"owner":app_owner,
                            "cohort_sha256":expected_cohort,"group_description":groups_description(cohort)}
                    def protected_file(kind, content):
                        path=directory/(kind+".request.json")
                        path.write_text(canonical(content),encoding="utf-8")
                        path.chmod(0o600)
                    protected_file("custody",fields)
                    entry._run_enrollment_draft("draft-custody",service)
                    custody=entry._data_json((directory/"custody.draft.json").read_bytes())
                    assert custody["draft"]["statement"]==declaration
                    assert custody["signable_utf8"]==canonical(declaration)
                    trial={**fields, "attestation":{"statement":declaration,"signature":custody_signature.hex()},
                           "evaluator":{"public_key":evaluator_public.hex(),"revision":authority.revision},
                           "policy_sha256":policy,"independent_comparison_sha256":base}
                    protected_file("trial",{**trial,"pinned_submission_sha256":digest("other evidence")})
                    with pytest.raises((PermissionError,ValueError)):
                        entry._run_enrollment_draft("draft-trial",service)
                    assert not (directory/"trial.draft.json").exists()
                    protected_file("trial",{**trial,"attestation":{**trial["attestation"],"signature":"0"*128}})
                    with pytest.raises(PermissionError,match="invalid_independent_attestation"):
                        entry._run_enrollment_draft("draft-trial",service)
                    assert not (directory/"trial.draft.json").exists()
                    protected_file("trial",trial)
                    stops=iter([lease,lease,lease,None])
                    with pytest.raises(PermissionError,match="publication_lease_lost"):
                        entry._run_enrollment_draft("draft-trial",SimpleNamespace(stopped=lambda:next(stops)))
                    # Even an inert intermediate file is not a successful
                    # command, and its shape cannot be a live trial grant.
                    abandoned=directory/"trial.draft.json"
                    assert entry._data_json(abandoned.read_bytes())["draft"]["status"]=="unsigned_research_draft"
                    abandoned.unlink()
                    entry._run_enrollment_draft("draft-trial",service)
                    request_draft=entry._data_json((directory/"trial.draft.json").read_bytes())
                    assert request_draft["draft"]=={"request":asdict(request),
                        "comparison_manifest_sha256":manifest,"status":"unsigned_research_draft"}
                    assert request_draft["signable_utf8"]==canonical(
                        ["eva-prospective-comparison-manifest/1",request.request_sha256,manifest])
                    assert stopped.get("operational",EXPOSURE) is None

                    # Signed transport is still not a reservation or result.
                    import time
                    from research_trial_preparation import (
                        FORMAT, OUTER, verified_research_material, verify_research_cohort,
                    )
                    outer={"format":OUTER,"request_sha256":request.request_sha256,
                           "submission_key":intent_key,"submission_sha256":stamp,
                           "base_comparison_sha256":base,"cohort_sha256":expected_cohort,
                           "expires_at":int(time.time())+180,"nonce":digest("one reserved research trial")}
                    outer_signature=custodian.sign(canonical(outer).encode()).hex()
                    spec={"format":FORMAT,"cohort_sha256":expected_cohort,
                          "comparison_manifest_sha256":manifest,"nonce":outer["nonce"],
                          "research_scope":{"statement":outer,"signature":outer_signature},
                          "grant":{"statement_json":canonical(declaration),"signature":custody_signature.hex(),
                                   "groups_json":canonical(groups_description(cohort))}}
                    with stopped.transaction():
                        material=verified_research_material(spec,request,stopped)
                        assert material.origin.wire==genuine
                        assert material.custody==attested and material.expires_at==outer["expires_at"]
                        verify_research_cohort(material,spec,request,authority,stopped,private_cohort)
                        for field in ("expires_at","submission_key","cohort_sha256","base_comparison_sha256"):
                            value=(outer[field]+1 if field=="expires_at" else intent_key[:-1]+
                                ("1" if intent_key.endswith("0") else "0") if field=="submission_key"
                                else digest("substituted sealed coordinate"))
                            changed={**outer,field:value}
                            altered={**spec,"research_scope":{"statement":changed,"signature":outer_signature}}
                            with pytest.raises(PermissionError):
                                verified_research_material(altered,request,stopped)
                        with pytest.raises(PermissionError,match="outer_coordinates"):
                            verified_research_material({**spec,"nonce":digest("other reservation")},request,stopped)
                        with pytest.raises(PermissionError,match="wrong_phase"):
                            verified_research_material(spec,request,stopped,predecessor=object())
                        with pytest.raises(PermissionError,match="distinct_current_authority"):
                            verify_research_cohort(material,spec,request,
                                EvaluatorAuthority(public,uid(),ROLE),stopped,private_cohort)
                    assert stopped.get("operational",EXPOSURE) is None
                def sign(m):
                    return evaluator_key.sign(canonical(["eva-prospective-comparison-manifest/1",request.request_sha256,m]).encode())
                def bind(wire=raw, pin=stamp, frozen=base, signature=sign(manifest), approve=approval):
                    return bind_scoped_research_inspection(wire,request,gate,approve,
                        pinned_submission_sha256=pin,comparison_manifest_sha256=frozen,
                        resolve_external_evaluator=resolve,expected_from_independent_evidence=lambda:None,
                        commitment_signature=signature)
                inspect=bind()
                assert callable(inspect)
                assert inspect("wrong-result",b"{}",bytes(64)) is None
                assert inspect("wrong-result",b"{}",bytes(64)) is None
                from eva.learning.research_submission import decode
                alternate=canonical({**decode(raw),"execution":digest("different calculation id")})
                other_pin=digest([WIRE,alternate])
                assert scoped(wire=alternate,pin=other_pin)==request  # old same-shape request does not disambiguate
                assert bind(wire=alternate) is None                   # exact reviewed wire only
                assert bind(wire=alternate,pin=other_pin) is None    # independent signed pin cannot be replaced
                assert bind(frozen=digest("substituted comparison")) is None
                assert bind(signature=sign(base)) is None             # old/base commitment cannot satisfy new scoped route
                assert bind(approve=None) is None
                assert scoped(approve=None) is None
                assert scoped(pin="") is None and scoped(pin=digest("other")) is None
                assert scoped(wire=canonical({**decode(raw),"local_observation":
                                              "cognition-stall:"+digest("new local id")})) is None
                assert scoped(scope=replace(expected_scope,pointer_epoch=epoch+1)) is None
                assert not reverify_external_request(replace(request,request_sha256=digest("changed")),gate,approval,**options)
                assert not prepare_external_request(gate,approval,operator_scope=replace(expected_scope,plan_sha256=digest("other")),**options)
                assert app.store.get("operational",EXPOSURE) is None and app.store.db.serialize()==before
                ledger=Ledger.provision(tmp_path/"independent-trial.sqlite")
                nonce=digest("protected test nonce")
                coordinates=(nonce,request.request_sha256,manifest,request.evaluator_key_sha256)
                assert ledger.register(*coordinates)
                def claim(item, challenge):
                    assert item==request and challenge==nonce
                    reservation=ledger.claim(*coordinates)
                    return reservation if reservation and ledger.begin_measurement(*coordinates) else None
                def current(scope, challenge):
                    assert scope==expected_scope and challenge==nonce
                    return ledger.current(*coordinates)
                transports=[]
                async def no_receipt(item, challenge):
                    transports.append((item,challenge))
                    return None
                def complete_local(item,challenge,qualification,observation,decision):
                    assert item is request and challenge==nonce
                    assert decision==digest(["eva-protected-ordinary-research-nonadoption/1",
                                             stamp,request.request_sha256,manifest,nonce])
                    return ledger.complete_without_issuance(coordinates,qualification=digest(qualification),
                                                            observation=digest(observation),decision=decision)
                intake=_OutcomeIntake(manifest, sign(manifest),lambda:None,no_receipt,6,
                                       complete_nonadoption=complete_local if ordinary else None,
                                       research_origin=_ScopedResearchOrigin(raw,stamp,base))
                options_forward=dict(request=request,nonce=nonce,resolve_external_evaluator=resolve,
                                     claim_nonce=claim,current_nonce=current)
                bad=replace(intake,research_origin=_ScopedResearchOrigin(alternate,other_pin,base))
                if ordinary:
                    with pytest.raises(AdmissionError,match="research_scope_required"):
                        await run_forward_assay(gate,approval,outcome_intake=None,**options_forward)
                    with pytest.raises(AdmissionError,match="research_nonadoption_custody_required"):
                        await run_forward_assay(gate,approval,
                            outcome_intake=replace(intake,complete_nonadoption=None),**options_forward)
                    assert not transports
                with pytest.raises(AdmissionError,match="forward_assay_research_(commitment_changed|scope_required)"):
                    await run_forward_assay(gate,approval,outcome_intake=bad,**options_forward)
                assert ledger.current(*coordinates) is None
                assert app.store.get("operational",EXPOSURE) is None
                reopened=Ledger(tmp_path/"independent-trial.sqlite")
                if ordinary:
                    assert await run_forward_assay(gate,approval,outcome_intake=intake,**options_forward)=={
                        "status":"completed_no_adoption","signing_authority":False,"adoption_allowed":False}
                    assert transports==[] and reopened.current(*coordinates) is None
                    assert reopened.read_nonadoption(coordinates) is not None
                else:
                    with pytest.raises(AdmissionError,match="forward_assay_receipt_unavailable"):
                        await run_forward_assay(gate,approval,outcome_intake=intake,**options_forward)
                    assert len(transports)==1 and reopened.current(*coordinates)==coordinates
                    assert reopened.read_nonadoption(coordinates) is None
                assert Ledger(tmp_path/"independent-trial.sqlite").claim(*coordinates) is None
                assert not Ledger(tmp_path/"independent-trial.sqlite").begin_measurement(*coordinates)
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
                if protected_writer is not None and not protected_writer.closed:
                    await protected_writer.close()
                if backend is not None:
                    await backend.close()
    asyncio.run(asyncio.wait_for(run(),90))
