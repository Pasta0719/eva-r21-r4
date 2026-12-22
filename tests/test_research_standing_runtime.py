"""Synthetic protected-side control derived from test_external_outcome_request.py.

This separately provisions a scope; it is not an ordinary-runtime enroller.
"""
import asyncio
import json
import os
from contextlib import ExitStack, closing, contextmanager
from dataclasses import replace
import sqlite3
from statistics import median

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


@pytest.mark.parametrize("real_host_entry,strict_growth,positive", [
    (False, False, False), (True, False, False),
    pytest.param(True, True, True, id="mechanism-positive"),
    pytest.param(True, True, False, id="growth-release-gate", marks=pytest.mark.skipif(
        os.environ.get("EVA_GROWTH_RELEASE_GATE") != "1", reason="opt-in blocking growth gate")),
])
def test_scoped_research_needs_real_existing_approval_and_exact_protected_pin(
    tmp_path,real_host_entry,strict_growth,positive,monkeypatch
):
    ordinary=True
    async def run():
        if ordinary:
            from eva.app import EVA
            (tmp_path/"profile").mkdir(mode=0o700)
            app=EVA(tmp_path/"profile"/"eva.sqlite",tmp_path/"profile"/"lab",autonomous_research=True)
            app.configure(background_reasoning=False,initiative=False,semantic_memory=False)
            from eva.learning.typed_method_inheritance import configure_local
            configure_local(app.store,True)  # Same as protected initialize_disposable.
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
                    if positive:
                        from automatic_synthetic_material import synthetic_cohort
                        from eva.cognition.experience_learning import task_key
                        later_manifest,later_files=synthetic_cohort("later")
                        for name,raw in later_files.items():
                            await observed(app,tmp_path,name,json.loads(raw))
                        _,later_group=next((k,g) for k,g in app.experience_learning.tables().items()
                                              if g["spec"]["dataset"]=="synthetic-later-0")
                        later_examples,later_sources=app.experience_learning._examples(later_group)
                        later_task=task_key(later_group,later_examples)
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
                if positive:
                    # Predeclared earlier positive arithmetic control; never retune negative evidence.
                    for group in range(2):
                        spec={"format":"eva-observed-examples/1","schema":{"dataset":f"operator-synthetic-{group}",
                              "context":"known synthetic arithmetic",
                              "criterion":"predeclared absolute total or median absolute reading",
                              "input_type":"nums","output_type":"num"}}
                        docs=[]
                        for split,count,start in (("training",6,821),("holdout",4,871),("replay",1,931)):
                            subjects=range(start+group*100,start+group*100+count)
                            if not group:
                                values=[[-n,n%13+3,-(n%23+9),n%19+42] for n in subjects]
                                expect=lambda x:sum(abs(v) for v in x)
                            else:
                                values=[[-n,n%17+3,-(n%7+12),n%19+17,n%23+8] for n in subjects]
                                expect=lambda x:median(abs(v) for v in x)
                            cases=[[x] if split=="replay" else [x,expect(x)] for x in values]
                            docs.append(await observed(protected_writer if ordinary else app,
                                isolated if ordinary else tmp_path,f"group-{group}-{split}.json",
                                {**spec,"split":split,"rows":cases}))
                        xs=node("input","nums")
                        mapped=node("map","nums",xs,node("abs","num",node("item","num")))
                        formula=node("median" if group else "sum","num",mapped)
                        cohort.append(SelectedPlan(*docs,{"input_type":"nums","output_type":"num","ast":formula}))
                else:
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
                if ordinary and not positive:
                    from eva.learning.proposal_methods import generate
                    grammar=generate(h.decode(genuine)["plan"])["proposals"]
                    reachable=[item.reference in grammar for item in cohort]
                    assert reachable[1] is False, "negative fixture second reference no longer outside typed grammar"
                    if strict_growth:
                        print("GROWTH_GATE_A_REFERENCE_REACHABILITY", reachable)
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
                if positive:
                    from prospective_scope_index import DOMAIN as INDEX
                    from post_cold_attribution import blind_commitment
                    blind_inputs=[[-18005,12,-3],[18083,-199],[-18200,5,19],[18026,-88,0]]
                    reference=later_manifest["groups"][0]["reference"]
                    blind_nonce=digest("independent fixed later blind salt")
                    blind=blind_commitment(blind_inputs,reference,nonce=blind_nonce)
                    later_scope=digest(["typed-observed-task/1",later_task,later_sources])
                    index={"format":INDEX,"owner":app_owner,"plan":plan,"components":[],
                        "entries":[{"task_scope":later_scope,"training":digest(later_examples["training"]),
                                    "blind":blind,"reservation":digest("separate protected later reservation")}]}
                    # Before A evaluation, independently freeze allowed B scope.
                    # The ordinary cold model cannot see the blind material/index.
                    applicability=digest(index)
                else:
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
                    assert decision==digest(outer)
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
                    import time, os
                    from eva.learning.forward_assay_witness import ForwardAssayContext, _HostedAdoption
                    from eva.learning.preview_start import _PreviewProfilePin, _start_preview
                    from eva.learning.standing_method_review import (ResearchStandingGrant, RESEARCH_STANDING,
                         _authorized, research_standing_claim)
                    expiry=int(time.time())+180
                    from hashlib import sha256
                    cohort_bytes=path.read_bytes()
                    cohort_sha=sha256(cohort_bytes).hexdigest()
                    outer={"format":RESEARCH_STANDING,"request_sha256":request.request_sha256,"nonce":nonce,
                         "submission_key":intent_key,"submission_sha256":stamp,"base_comparison_sha256":base,
                         "cohort_sha256":cohort_sha,"expires_at":expiry}
                    capture=[]
                    forward=ForwardAssayContext(**options_forward,outcome_intake=intake,
                         hosted_adoption=_HostedAdoption(request),operator_capture_sink=lambda take:(capture.append(take) or True))
                    grant=ResearchStandingGrant.freeze(intent_key,raw,stamp,expiry,cohort,methods,
                           Attestation(declaration,custody_signature),forward_assay=forward,
                           outer_json=canonical(outer),outer_signature=custodian.sign(canonical(outer).encode()),
                           cohort_sha256=cohort_sha)
                    exact_claim=research_standing_claim(app_owner,Attestation(declaration,custody_signature))
                    with app.store.transaction():
                        assert _authorized(app.store,grant)[0]==exact_claim
                        assert _authorized(app.store,replace(grant,expires_at=expiry+1)) is None
                        assert _authorized(app.store,replace(grant,cohort_sha256=digest("changed"))) is None
                        assert _authorized(app.store,replace(grant,forward_assay=replace(forward,
                            nonce=digest("new ledger nonce")))) is None
                        assert _authorized(app.store,replace(grant,raw_submission=alternate)) is None
                        assert _authorized(app.store,replace(grant,outer_signature=bytes(64))) is None
                    await app.close()
                    root=tmp_path/"profile"
                    for f in (root,root/"lab",root/"eva.sqlite"):
                        os.chmod(f,0o700 if f.is_dir() else 0o600)
                    if (root/"eva.sqlite.backup").exists():
                        os.chmod(root/"eva.sqlite.backup",0o600)
                    ds=(root/"eva.sqlite").stat(); rs=root.stat()
                    pin=_PreviewProfilePin(root,(rs.st_dev,rs.st_ino),(ds.st_dev,ds.st_ino),app_owner)
                    with pytest.raises(ValueError,match="requires_protected_evaluator_start"):
                        await _start_preview(pin,standing_grant=grant)
                    with pytest.raises(PermissionError,match="evaluator_not_admitted"):
                        await _start_preview(pin,standing_grant=grant,operator_cohort=private_cohort,
                                             evaluator_claim="wrong")
                    if real_host_entry:
                        from dataclasses import asdict
                        from cryptography.hazmat.primitives import serialization
                        from deployment_material import _prepared_warm
                        from research_trial_preparation import FORMAT
                        from warm_operator import _run_prepared_warm
                        import prepare_operator_trial as op
                        work=tmp_path/"protected-evaluator"
                        work.mkdir(mode=0o700)
                        (work/"cohort.sqlite").write_bytes(cohort_bytes)
                        (work/"cohort.sqlite").chmod(0o400)
                        (work/"signer.ed25519").write_bytes(evaluator_key.private_bytes(
                            serialization.Encoding.Raw,serialization.PrivateFormat.Raw,serialization.NoEncryption()))
                        (work/"signer.ed25519").chmod(0o600)
                        spec={"format":FORMAT,"request":asdict(request),"nonce":nonce,
                            "comparison_manifest_sha256":manifest,"commitment_signature":sign(manifest).hex(),
                            "cohort_sha256":cohort_sha,"deadline":70,"claim":exact_claim,
                            "research_scope":{"statement":outer,"signature":grant.outer_signature.hex()},
                            "grant":{"statement_json":grant.statement_json,"signature":grant.signature.hex(),
                                     "groups_json":canonical(groups_description(cohort))}}
                        # Exercise post-head-move coordinates without manufacturing
                        # a child or a passing independent result.
                        from eva.learning.independent_source_custody import Authority
                        from eva.learning.preview_commit_corroboration import _ClosedReadStore
                        from research_trial_preparation import authenticated_publication_coordinates
                        with closing(sqlite3.connect(root/"eva.sqlite")) as connection:
                            connection.row_factory=sqlite3.Row
                            stopped_store=_ClosedReadStore(connection)
                            pinned_custodian=Authority(public,revision)
                            with stopped_store.transaction():
                                assert authenticated_publication_coordinates(
                                    spec,request,pinned_custodian,stopped_store)==(exact_claim,grant.review_hash)
                                with pytest.raises(PermissionError,match="publication_custodian_changed"):
                                    authenticated_publication_coordinates(
                                        spec,request,Authority(bytes(32),revision),stopped_store)
                                with pytest.raises(PermissionError,match="publication_claim_changed"):
                                    authenticated_publication_coordinates(
                                        {**spec,"claim":"unrelated"},request,pinned_custodian,stopped_store)
                        (work/"incoming.json").write_text(canonical(spec))
                        (work/"incoming.json").chmod(0o600)
                        monkeypatch.setattr(op,"_PRIVATE",work)
                        monkeypatch.setattr(op,"_PROFILE",root)
                        lease={"format":"eva-preview-warm-stopped/1","profile_dev":pin.root_id[0],
                               "profile_ino":pin.root_id[1],"database_dev":pin.db_id[0],"database_ino":pin.db_id[1]}
                        def lookup(scope):
                            return authority if scope==expected_scope else None
                        # Deliberately deny physical access to the fixture
                        # cohort/key: lease refusal precedes either open.
                        import deployment_material as material_module
                        real_open=material_module._file_bytes
                        real_cohort=material_module._cohort
                        with monkeypatch.context() as guard:
                            def checked_file(path,*args,**kwargs):
                                assert path.name=="incoming.json"
                                return real_open(path,*args,**kwargs)
                            def no_cohort(*args,**kwargs):
                                pytest.fail("private cohort opened before verified origin")
                            guard.setattr(material_module,"_file_bytes",checked_file)
                            guard.setattr(material_module,"_cohort",no_cohort)
                            with pytest.raises(PermissionError,match="preview_research_stop_lease_required"):
                                op._prepare(authority=lookup,stopped_lookup=lambda:None)
                        assert material_module._cohort is real_cohort
                        assert not (work/"operator.sqlite").exists()
                        op._prepare(authority=lookup,stopped_lookup=lambda:lease)
                        reopened=Ledger(work/"operator.sqlite")
                        assert reopened.current(*coordinates) is None
                        # The host controller dispatches exactly the v3 trial from
                        # the ordinary run path, without any predetermined B.
                        # This shim replaces the outer WSL UID/namespace launch;
                        # the independent material gate and worker are real.
                        import wsl_preview as host
                        import supervise_phase
                        from types import SimpleNamespace
                        trust=tmp_path/"trust"
                        trust.mkdir(mode=0o700)
                        (trust/"custodian.pub").write_bytes(public)
                        cold=tmp_path/"empty-cold"
                        cold.mkdir(mode=0o700)
                        protected_root=tmp_path/"enclosure"
                        protected_root.mkdir(mode=0o700)
                        work.rename(protected_root/"trial")
                        work=protected_root/"trial"
                        reopened=Ledger(work/"operator.sqlite")
                        cfg=dict(warm=root,cold=cold,private=protected_root,trust=trust,
                                 evaluator_uid=os.getuid(),cold_uid=os.getuid()+1)
                        cfg["state"]=tmp_path
                        saved_pin=dict(root=list(pin.root_id),db=list(pin.db_id))
                        (tmp_path/"profile.json").write_text(canonical(saved_pin))
                        fake_launch=SimpleNamespace(command=("evaluate",),executable="python",
                                                    home="/",uid=os.getuid(),gid=os.getgid(),deadline=70)
                        calls=[]
                        def process(**options):
                            calls.append(options["argv"][:1])
                            assert options["isolated"] is True and options["stopped_lookup"]()==lease
                            if options["argv"]==("evaluate",):
                                with _prepared_warm(work,root,authority_lookup=options["authority_lookup"],
                                                    stopped_lookup=options["stopped_lookup"]) as installed:
                                    return asyncio.run(_run_prepared_warm(**installed))
                            assert options["argv"]==("publish-research",public.hex())
                            import wsl_evaluator_entry as entry
                            service=SimpleNamespace(stopped=options["stopped_lookup"],authority=options["authority_lookup"])
                            with monkeypatch.context() as p:
                                p.setattr(entry,"_PRIVATE",work)
                                p.setattr(entry,"_PROFILE",root)
                                entry._publish(service,research_custodian_public=public)
                        with monkeypatch.context() as m:
                            m.setattr(supervise_phase,"_supervise_phase",process)
                            m.setattr(host,"_role_uids",lambda cfg:(os.getuid(),os.getuid()+1))
                            m.setattr(host,"_idle",lambda *uids:True)
                            m.setattr(host,"_trusted_path",lambda path,**kw:str(path))
                            m.setattr(host,"_check_warm_pin",lambda cfg:saved_pin)
                            m.setattr(host,"_authority_lookup",lambda cfg:lookup)
                            from eva.learning import preview_operator_host
                            from eva.perception import file_access
                            m.setattr(preview_operator_host,"_private_path",lambda *args,**kwargs:None)
                            m.setattr(file_access,"_linux_mounts",lambda *_:None)
                            def file_bytes(path,**kw):
                                if path in {trust/"custodian.pub",tmp_path/"profile.json"}:
                                    kw["uid"]=os.getuid()
                                return real_open(path,**kw)
                            m.setattr(material_module,"_file_bytes",file_bytes)
                            def no_publish(*args,**kwargs):
                                pytest.fail("measured nonadoption was routed to publication")
                            if not strict_growth:
                                m.setattr(host,"_publish_research_after_warm",no_publish)
                            def launch(*,mode):
                                assert mode in {"evaluate","publish-research"}
                                return SimpleNamespace(**{**vars(fake_launch),"command":(mode,)})
                            # Fail closed when custody changes before the worker
                            # starts; then run the unstaged variant.
                            (trust/"custodian.pub").write_bytes(bytes(32))
                            with pytest.raises(PermissionError,match="custody_signature|parent_custody"):
                                await asyncio.to_thread(host._trial,cfg,SimpleNamespace(role=launch,preflight=lambda:None))
                            assert not calls and reopened.current(*coordinates) is None
                            (trust/"custodian.pub").write_bytes(public)
                            if strict_growth:
                                # Invoke the user-facing run dispatcher. Only the
                                # outer WSL bootstrap/UID/namespace is a portable
                                # shim; do not replace the evaluator or its outcome.
                                from eva.learning import preview_operator_host
                                class SupervisorOS:
                                    def __getattr__(self,name):
                                        return getattr(os,name)
                                    def getuid(self):
                                        return 0
                                    def geteuid(self):
                                        return 0
                                m.setattr(host,"os",SupervisorOS())
                                m.setattr(host,"_role_uids",lambda cfg:(cfg["evaluator_uid"],cfg["cold_uid"]))
                                m.setattr(host,"_config",lambda:cfg)
                                m.setattr(host,"_bootstrap",lambda cfg:None)
                                m.setattr(preview_operator_host,"_native_users",lambda:True)
                                m.setattr(host,"_locked_phase",lambda cfg:os.open(tmp_path,os.O_DIRECTORY))
                                m.setattr(host,"_bound_cfg",lambda cfg:SimpleNamespace(role=launch,preflight=lambda:None))
                                m.setattr(host,"_preflight",lambda cfg,warm:None)
                                m.setattr(host,"_followup_phase",lambda cfg,lock,action:(cfg,None,None))
                                # File ownership stays bound to the real fixture
                                # owner even though the top-level root gate is shimmed.
                                file_uid=cfg["evaluator_uid"]
                                def read_fixture_file(path,**kw):
                                    if path in {trust/"custodian.pub",tmp_path/"profile.json"}:
                                        kw["uid"]=file_uid
                                    return real_open(path,**kw)
                                m.setattr(material_module,"_file_bytes",read_fixture_file)
                                code=await asyncio.to_thread(host._main,["run"])
                            else:
                                assert (await asyncio.to_thread(host._trial,cfg,SimpleNamespace(role=launch,preflight=lambda:None))
                                        =="measured_no_adoption")
                        if positive:
                            if code==3:
                                from growth_gate import measured_rejection
                                print("POSITIVE_WITNESS_MEASURED_NEGATIVE",measured_rejection(reopened,coordinates,root))
                            assert code==0, f"positive selected-method launcher stopped with {code}"
                            assert calls==[("evaluate",),("publish-research",)] and not tuple(cold.iterdir())
                            assert reopened.read_native_current(coordinates) is not None
                            assert reopened.read_nonadoption(coordinates) is None
                            from eva.learning.preview_retained_snapshot import _NAME
                            assert (work/"retained"/"closed.json").is_file()
                            assert (work/"retained"/_NAME).is_file()
                            await _mechanism_cold_research(root,cold,work/"retained",pin,authority,
                                                           expected_scope,index,later_task)
                            original_proof_sha=json.loads((work/"retained"/"closed.json").read_text())["retained_sha256"]
                            b_receipt = await compare_after_cold(cold,later_task,later_examples,later_scope,
                                blind_inputs,reference,blind_nonce,index,original_proof_sha=original_proof_sha,
                                portable_open=portable_fixture_snapshot)
                            await _verify_b_cold_inherited(cold,work/"retained",authority,b_receipt)
                            # Separate protected nomination diagnostic, not B admission.
                            await active_a_baseline(cold,work/"retained",authority,index,later_task,
                                                    later_examples["training"],later_scope)
                        else:
                            if strict_growth:
                                from growth_gate import require_a_adoption
                                require_a_adoption(code, reopened, coordinates, root, cold)
                            assert calls==[("evaluate",)] and not tuple(cold.iterdir())
                            # Use the actual independently recorded rejection; no
                            # synthetic receipt or modified candidate can publish it.
                            from research_trial_preparation import publish_stopped_research
                            retained=work/"isolated-retained"
                            retained.mkdir(mode=0o700)
                            warm_fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
                            retained_fd=os.open(retained,os.O_RDONLY|os.O_DIRECTORY)
                            try:
                                pub=dict(spec=spec,request=request,pinned_custodian=pinned_custodian,
                                         ledger=reopened,coordinates=coordinates,warm_fd=warm_fd,
                                         retained_fd=retained_fd,pinned_file=pin.db_id,
                                         stopped_lease=lambda:True,current_evaluator=lambda _:authority)
                                assert reopened.read_nonadoption(coordinates) is not None
                                assert reopened.read_native_current(coordinates) is None
                                with pytest.raises(PermissionError,match="stop_lease_required"):
                                    publish_stopped_research(**{**pub,"stopped_lease":lambda:False})
                                with pytest.raises(PermissionError,match="ledger_coordinates_changed"):
                                    publish_stopped_research(**{**pub,"coordinates":coordinates[::-1]})
                                with pytest.raises(PermissionError,match="publication_refused"):
                                    publish_stopped_research(**pub)
                                assert not tuple(retained.iterdir())
                                import wsl_evaluator_entry
                                from types import SimpleNamespace
                                with monkeypatch.context() as entry:
                                    entry.setattr(wsl_evaluator_entry,"_PRIVATE",work)
                                    entry.setattr(wsl_evaluator_entry,"_PROFILE",root)
                                    with pytest.raises(PermissionError,match="publication_not_issued"):
                                        wsl_evaluator_entry._publish(
                                            SimpleNamespace(stopped=lambda:lease,authority=lookup),
                                            research_custodian_public=public)
                                    assert not (work/"retained").exists()
                            finally:
                                os.close(retained_fd)
                                os.close(warm_fd)
                            with pytest.raises(PermissionError,match="existing_or_changed_claim"):
                                with _prepared_warm(work,root,authority_lookup=lookup,stopped_lookup=lambda:lease):
                                    assert False
                        from eva.memory import Store
                        from types import SimpleNamespace
                        app=SimpleNamespace(store=Store(root/"eva.sqlite"),closed=False)
                        async def close():
                            app.store.db.close()
                            app.closed=True
                        app.close=close
                    else:
                        app=await _start_preview(pin,standing_grant=grant,operator_cohort=private_cohort,
                                               evaluator_claim=exact_claim)
                        assert not app.resumed
                        assert app.workers
                        while app.workers:
                            await asyncio.sleep(.05)
                        assert len(capture)==1 and callable(capture[0])
                    if positive:
                        assert app.store.get("operational",exact_claim)["status"]=="adopted"
                        assert app.store.genome()["genome_id"]!=head and SLOT in app.store.genome()
                        [(qualification,record)]=app.store.rows("operational",kind="private_protected_method_qualification")
                        assert record["finding"]=="observed_labelled_exactness_gain"
                        assert record["live_adoption_allowed"] is False
                        print("POSITIVE_WITNESS_SIGNED_PUBLISHED_AND_REOPENED",
                              [(g["incumbent"]["exact_matches"],g["selected"]["exact_matches"])
                                  for g in record["measurement"]["groups"]])
                        assert not reopened.begin_measurement(*coordinates)
                        return
                    assert app.store.get("operational",exact_claim)["status"]=="evaluated_without_adoption"
                    assert transports==[] and reopened.current(*coordinates) is None
                    assert reopened.read_nonadoption(coordinates) is not None
                    assert reopened.claim(*coordinates) is None
                else:
                    with pytest.raises(AdmissionError,match="forward_assay_receipt_unavailable"):
                        await run_forward_assay(gate,approval,outcome_intake=intake,**options_forward)
                    assert len(transports)==1 and reopened.current(*coordinates)==coordinates
                    assert reopened.read_nonadoption(coordinates) is None
                assert not reopened.begin_measurement(*coordinates)
                assert app.store.genome()["genome_id"]==head and SLOT not in app.store.genome()
                [(qualification,record)]=app.store.rows("operational",kind="private_protected_method_qualification")
                assert record["live_adoption_allowed"] is False and record["measurement"]["promotion_authority"] is False
                # Never reopen the exposed cohort. Only request preparation can
                # be queried again, which rejects the already consumed approval.
                if not ordinary:
                    assert not reverify_external_request(request,gate,approval,**options)
                    assert scoped() is None
                print({"study":study.protocol_id,"request":request.request_sha256,"qualification":qualification,
                       "finding":record["finding"],"spent":len(app.store.get("operational",EXPOSURE)["spent"]),
                       "exact":[(g["incumbent"]["exact_matches"],g["selected"]["exact_matches"])
                                for g in record["measurement"]["groups"]],
                       "method_installed":False,"independent_outcome_signed":False})
            finally:
                if not app.closed:
                    await app.close()
                if protected_writer is not None and not protected_writer.closed:
                    await protected_writer.close()
                if backend is not None:
                    await backend.close()
    # Match the protected supervisor's file-creation mask, including close
    # after deliberately rejecting a pinned claim.
    old_mask=__import__("os").umask(0o077)
    try:
        asyncio.run(asyncio.wait_for(run(),175 if positive else 90))
    finally:
        __import__("os").umask(old_mask)


def test_fixed_task_publisher_refuses_research_before_creating_retained(monkeypatch):
    from types import SimpleNamespace
    import deployment_material
    import wsl_evaluator_entry

    # Model of the protected boundary: no filesystem path should be opened.
    row = dict.fromkeys(deployment_material._SPEC_FIELDS)
    row.update(format="eva-preview-operator-trial/3", research_scope={})
    monkeypatch.setattr(deployment_material, "_read_scope", lambda root: (row, None, None, None))
    with pytest.raises(PermissionError, match="requires_separate_validated_cold_handoff"):
        wsl_evaluator_entry._publish(SimpleNamespace(stopped=lambda: {}))



def test_research_publisher_launch_uses_exact_private_inventory(tmp_path,monkeypatch):
    import os
    from pathlib import Path
    from eva.perception import file_access
    from wsl_warm_launch import _WarmStage
    base=tmp_path/"trial"
    base.mkdir(mode=0o700)
    stage=_WarmStage(tmp_path,Path("/usr"),Path("/usr/bin/python3"),tmp_path,
                     os.geteuid(),os.getegid(),tmp_path,tmp_path/"profile",tmp_path,30)
    monkeypatch.setattr(_WarmStage,"verify_directory_permissions",lambda self:None)
    monkeypatch.setattr(file_access,"_linux_mounts",lambda path:None)
    with pytest.raises(PermissionError,match="preflight_required"):
        stage.role(mode="publish-research")
    for name in ("trial.json","operator.sqlite","signer.ed25519","cohort.sqlite","incoming.json"):
        (base/name).touch(mode=0o600)
    object.__setattr__(stage,"_passed",True)
    cmd=stage.role(mode="publish-research").command
    assert ("--unshare-net" in cmd and cmd[-1]=="publish-research")
    for name,source in (("cohort.sqlite","/dev/null"),("signer.ed25519","/dev/null"),
                        ("incoming.json","/dev/null"),("operator.sqlite",str(base/"operator.sqlite")),
                        ("trial.json",str(base/"trial.json"))):
        dest=cmd.index("/operator-private/"+name)
        assert cmd[dest-2:dest]==("--ro-bind",source)
    (base/"operator.sqlite-wal").touch(mode=0o600)
    object.__setattr__(stage,"_passed",True)
    with pytest.raises(PermissionError,match="untrusted_inventory"):
        stage.role(mode="publish-research")


async def _mechanism_cold_research(root,cold,retained,original,authority,expected_scope,index,later_task):
    """No restart-time imports; B follows an already indexed approved corpus."""
    from pathlib import Path
    from hashlib import sha256
    from socket import socketpair, SOCK_SEQPACKET
    from cold_operator import _consume_closed_db, _open_cold_research
    from continuation_lamq import Transport, _request
    from eva.learning.preview_retained_snapshot import _NAME, _load_supervised_retained_file
    from eva.learning.preview_start import _PreviewProfilePin
    from eva.preview_model_transport import MODEL, BACKEND
    from test_cognition_session import assessment

    binding=json.loads((retained/"closed.json").read_text())
    copy=cold/"eva.sqlite"
    (cold/"lab").mkdir(mode=0o700)
    original_fd=os.open(root,os.O_DIRECTORY)
    try:
        fd=os.open(copy,os.O_CREAT|os.O_WRONLY|os.O_EXCL,0o600)
        try:
            with os.fdopen(fd,"wb",closefd=False) as f:
                assert _consume_closed_db(original_fd,os.getuid(),original.db_id,f.write)==binding["database_sha256"]
                f.flush()
                os.fsync(fd)
        finally:
            os.close(fd)
    finally:
        os.close(original_fd)
    assert sha256(copy.read_bytes()).hexdigest()==binding["database_sha256"]
    ds,rs=copy.stat(),cold.stat()
    assert (ds.st_dev,ds.st_ino)!=original.db_id
    pin=_PreviewProfilePin(cold,(rs.st_dev,rs.st_ino),(ds.st_dev,ds.st_ino),original.owner)
    proof_fd=os.open(retained/_NAME,os.O_RDONLY|os.O_NOFOLLOW)
    a,b=socketpair(type=SOCK_SEQPACKET)
    b.setblocking(False)
    requests=[]
    branch=[]
    b_steps=[]
    async def approved_stub():
        loop=asyncio.get_running_loop()
        while True:
            data=await loop.sock_recv(b,256*1024)
            if not data:
                return
            method,path,body=_request(data) # No mock of local relay's request restrictions.
            status=200
            if path=="/v1/models":
                output={"data":[{"id":MODEL,"context_length":8192,
                    "structured_mode":"json_schema","capabilities":["chat","structured"]}]}
                payload=canonical(output).encode()
            elif path=="/v1/chat/completions":
                wire=json.loads(body)
                packet=json.loads(wire["messages"][-1]["content"])
                requests.append((packet.get("cognition_stage"),tuple(sorted(packet))))
                # Exercise an ordinary model action against sources already
                # selected by the runtime. This is scripted reasoning, not an
                # autonomously chosen goal or a fixture-inserted task row.
                session_packet=packet.get("session") or {}
                scopes=packet.get("datasets") or []
                selecting=packet.get("budget_phase")=="select"
                old_branch,old_steps=list(branch),list(b_steps)
                child=session_packet.get("origin")=="cognition_branch" and branch
                if packet.get("cognition_stage")=="learn":
                    matches=[d for d in scopes if d["dataset"]=="synthetic-later-0"]
                    assert len(matches)==1
                    b_steps.append("learn_dataset")
                    answer={"dataset":matches[0]["id"]}
                elif child:
                    if len(branch)==1 and session_packet.get("id"):
                        branch.append(session_packet["id"])
                    if any(o.get("kind") in {"skill_result","evaluation_failure"} for o in packet.get("recent_outcomes",[])):
                        b_steps.append("result")
                        answer=assessment("finish")
                    elif "prepared" not in b_steps and "prepare_learning" in packet.get("available_actions",[]):
                        ref=packet["sources"][0]
                        exact=ref["text"].strip()[:48]
                        b_steps.append("prepared")
                        answer=assessment("prepare_learning",source=ref["id"],quote=exact,
                            missing="既知の観測から最大絶対値の再利用可能な処理を獲得したい",
                            learning_task={"dataset":"synthetic-later-0","operation":"最大絶対値",
                                "criterion":"Exact numeric equality","input_type":"nums","output_type":"num",
                                "collection":"既存の訓練・独立評価・再実行の分割を使用"})
                    elif "learn" in packet.get("available_actions",[]) and scopes:
                        b_steps.append("learn")
                        answer=assessment("learn",missing="最大絶対値の再利用可能な処理能力が不足")
                    else:
                        answer=assessment("wait",reason="比較可能な教材が提示されていない")
                elif ("branch" in packet.get("available_actions",[]) and packet.get("sources")
                      and not branch and session_packet.get("id")):
                    ref=packet["sources"][0]
                    exact=ref["text"].strip()[:48]
                    assert exact
                    branch.append(session_packet["id"])
                    answer=assessment("branch",source=ref["id"],quote=exact,
                        question="最大絶対偏差を取り出す処理を獲得できるか？",
                        goal="保存された計測系列で頑健性の条件を定義する",
                        hypothesis="符号反転で値が変わらなくても極端値への感度は変わり得る",
                        understanding="既存記録は条件を限定した観測であり、別の性質は未検証",
                        missing="極端値ひとつを加えたときの観測値の変化",
                        reason="従来の計算比較とは異なる性質を既存資料に基づいて調べる")
                else:
                    answer=assessment("finish")
                if selecting:
                    branch[:],b_steps[:]=old_branch,old_steps
                    answer={"action":answer["action"]}
                msg={"role":"assistant","content":canonical(answer)}
                if wire.get("stream"):
                    chunk={"choices":[{"index":0,"delta":{"content":msg["content"]},"finish_reason":"stop"}]}
                    payload=("data: "+canonical(chunk)+"\n\ndata: [DONE]\n\n").encode()
                else:
                    payload=canonical({"choices":[{"message":msg,"finish_reason":"stop"}]}).encode()
            else:
                status=404
                payload=b"{}"
            for frame in (f"H{status}".encode(),b"D"+payload,b"E"):
                await loop.sock_sendall(b,frame)

    relay=Transport(a)
    role=asyncio.create_task(approved_stub())
    try:
        entry=_load_supervised_retained_file(proof_fd,binding["retained_sha256"],operator_uid=os.geteuid())
        cold_app,verify=await _open_cold_research(pin=pin,snapshot_fd=proof_fd,
                    snapshot_sha256=binding["retained_sha256"],operator_uid=os.geteuid(),
                    current_evaluator=lambda expected:authority if expected==entry.expected else None,
                    transport=relay,scope_index_reader=lambda commitment:index if digest(index)==commitment else None, capture_matched=True)
        try:
            assert cold_app.resumed and cold_app._autonomous_research
            assert set(cold_app.registry.transports)=={BACKEND}
            assert verify().method_id==entry.link.method_id
            assert not (cold/"later-task.json").exists()
            from continuation_runtime import await_ordinary_stop
            disposition = await await_ordinary_stop(cold_app,75,verify=verify)
            assert disposition == "matched_acquisition_stopped", (disposition,b_steps,requests)
            assert requests[0][0]=="reason"
            assert branch
            original_id=branch[0]
            original=cold_app.store.get("operational",original_id)
            [new_id]=[e["child_id"] for e in original["journal"] if e["kind"]=="related_activity" and e["status"]=="branched"]
            assert original_id!=new_id
            child=cold_app.store.get("operational",new_id)
            assert child["seed"]["table"]=="cognition_branch" and child["parent_id"]==original_id
            assert child["seed"]["label"]=="最大絶対偏差を取り出す処理を獲得できるか？"
            assert any(e["kind"]=="related_activity" and e["status"]=="branched"
                   and e["child_id"]==new_id for e in original["journal"])
            assert verify().method_id==entry.link.method_id
            journal=child["journal"]
            print("POSITIVE_WITNESS_B_STEPS",b_steps,
                  [(e["kind"],e.get("status")) for e in journal])
            assert any(e["kind"]=="learning_preparation" for e in journal)
            [(key,row)]=[(k,r) for k,r in cold_app.store.rows("experience_learning")
                     if r.get("origin_id")==new_id and r.get("task")==later_task]
            assert row["state"]=="applied"
            assert row.get("holdout_score")==1.0
            skills=[x for x in cold_app.store.genome()["inherited_skill_ids"]
                    if cold_app.store.get("skills",x)["task"]==later_task]
            assert len(skills)==1
            typed=cold_app.store.rows("operational",kind="typed_method_acquisition")
            assert any(r["method_id"]==verify().method_id and r["status"]=="adopted" for _,r in typed)
            print("POSITIVE_WITNESS_COLD_ORDINARY_B_ACQUIRED",len(requests),row["state"],row["holdout_score"])
        finally:
            await cold_app.close()
        assert not any(copy.with_name(copy.name+x).exists() for x in ("-wal","-shm"))
    finally:
        role.cancel()
        await asyncio.gather(role,return_exceptions=True)
        os.close(proof_fd)
        a.close()
        b.close()


async def compare_after_cold(cold,later_task,later_examples,later_scope,blind_inputs,reference,blind_nonce,index, *, original_proof_sha, portable_open=None):
    """Test-host comparator only; called outside the closed cognition runtime."""
    from dataclasses import asdict
    import stat, time
    from hashlib import sha256
    from eva.laboratory.guarded_input import bound_source
    from eva.learning import Task
    from matched_cold_control import DOMAIN, Match, Precommit, compare_matched_acquisition
    from matched_factual_capture import corroborate_factual_record, factual_record_sha256
    from post_cold_attribution import ordinary_task_hash
    from post_cold_evidence import ReadOnlySnapshot, locate_unique_use, open_stopped_snapshot

    facts=cold/"matched-factual"
    header=json.loads((facts/"capture.json").read_text())
    completion=json.loads((facts/"completion.json").read_text())
    task=Task(later_task,"観測された例からの限定操作","nums","num",
              later_examples["training"],later_examples["holdout"])
    public_replay=[x for x, in later_examples["replay"]]
    [leaf]=index["entries"]
    assert header["scope"]==later_scope==leaf["task_scope"]
    assert header["wall_s"]==60
    base=Precommit(header["owner"],header["parent"],header["pointer_epoch"],header["method"],
                    header["plan"],later_scope,ordinary_task_hash(task,public_replay),
                    leaf["blind"],int(time.time())+210,header["wall_s"])
    match=Match(base,header["state_sha256"],header["resource_policy_sha256"],
                    header["attempt_sha256"],factual_record_sha256(header,completion))

    def pin(root):
        db=root/"eva.sqlite"
        rs,ds=root.stat(),db.stat()
        assert stat.S_ISREG(ds.st_mode) and ds.st_nlink==1
        return ReadOnlySnapshot(root,(rs.st_dev,rs.st_ino),(ds.st_dev,ds.st_ino),
                                  sha256(db.read_bytes()).hexdigest())
    before_pin,after_pin=pin(facts),pin(cold)
    assert before_pin.database_sha256==header["snapshot_sha256"]

    def stopped():
        return all(not (r/("eva.sqlite"+suffix)).exists()
                   for r in (cold,facts) for suffix in ("-wal","-shm","-journal",".recovery-required"))
    assert stopped()
    open_exact=portable_open or open_stopped_snapshot
    with open_exact(before_pin,stop_lease=stopped) as before,             open_exact(after_pin,stop_lease=stopped) as after:
        event,exp=locate_unique_use(before,after,task,base,stop_lease=stopped)
        actual=after.get("experience_learning",exp)
        attempt=actual["evaluation_attempt"]
        event_proof=after.get("operational","learning-origin-commit:"+event)
        typed="typed-method-acquisition:"+event_proof["candidate"]

        def capture_ok(m,e,x):
            return (m==match and e==event and x==exp and stopped()
                    and corroborate_factual_record(header,completion,match=m,
                        snapshot_sha256=before_pin.database_sha256,typed_use_ref=typed,task_key=later_task))

        ledger=Ledger.provision(cold.parent/"test-b-independent-ledger.sqlite")
        coords=(leaf["reservation"],digest([DOMAIN,asdict(match)]),leaf["blind"],digest("test independent B assessor"))
        assert ledger.register(*coords) and ledger.claim(*coords)==coords
        result=await compare_matched_acquisition(before=before,after=after,task=task,public_replay=public_replay,
            match=match,attempt=attempt,event_id=event,experience_id=exp,
            read_blind=lambda:(blind_inputs,reference,blind_nonce),checked_capture=capture_ok,
            source_check=bound_source(stopped,before.transaction),ledger=ledger,coordinates=coords)
        print("POSITIVE_WITNESS_B_NATIVE_COMPARISON",result["status"],result["metric"])
        assert result["status"]=="validated_acquisition_advantage"
        assert result["adoption_allowed"] is False and result["task_choice_compared"] is False
        # Proof for C staging comes from the same independently matched B.
        # Root-only filesystem identity is simulated exclusively here.
        from unittest.mock import patch
        import matched_research_retention as retention
        from matched_research_projection import bind_protected_comparison, corroborate_research_anchor
        coords=dict(original_install_sha256=original_proof_sha,
                    after_database_sha256=after_pin.database_sha256,
                    event=event,experience=exp,stop_lease=stopped)
        protected_record=bind_protected_comparison(before,after,task,match,result,**coords)
        archive=cold.parent/"protected-b-readback"
        archive.mkdir(mode=0o700)
        def fixture_directory(path):
            assert path==archive
            return os.open(path,os.O_DIRECTORY|os.O_NOFOLLOW)
        def protected_bytes(path,*,uid,limit,private):
            assert uid==0 and limit==4096 and private
            return path.read_bytes()
        expected=corroborate_research_anchor(before,after,task,match,**coords)
        leaf_id=digest([DOMAIN,asdict(match)])
        with patch.object(retention,"_state_fd",fixture_directory), patch.object(retention,"_file_bytes",protected_bytes):
            retention.retain_stopped(archive,leaf_id,canonical(protected_record).encode(),live=stopped)
            view=retention.read_research_result(archive,expected=expected,
                    authenticated_sha256=digest(protected_record),live=lambda _: stopped())
        assert expected.request_sha256==leaf_id and expected.event==event and expected.experience==exp
        assert view=={"kind":"matched_research_comparison",**result}
        print("POSITIVE_WITNESS_B_PROTECTED_READBACK",view["status"])
        skill_id=actual["skill_id"]
        from matched_research_projection import ColdResearchReceipt

        # Portable trusted-host handoff: the independently checked payload
        # crosses from the closed archive into the next live role, never the
        # archive, labels, key or a model-generated claim.
        receipt=ColdResearchReceipt(expected,lambda a: view if a==expected else None)
        return {"research_receipt":receipt,"database_sha256":after_pin.database_sha256,"owner":base.owner,
                "method_a":base.method_id,"head":after.genome()["genome_id"],
                "event":event,"skill":skill_id,"task":task.key,
                "program_sha256":digest(after.get("skills",skill_id)["executable_representation"])}


@contextmanager
def portable_fixture_snapshot(pin, *, stop_lease):
    """Software-only snapshot test equivalent, not a production substitute."""
    from eva.learning.preview_commit_corroboration import _ClosedReadStore
    from hashlib import sha256
    file=pin.root/"eva.sqlite"
    def current():
        r,s=pin.root.stat(),file.stat()
        return (stop_lease() and (r.st_dev,r.st_ino)==pin.root_id
                and (s.st_dev,s.st_ino)==pin.database_id
                and sha256(file.read_bytes()).hexdigest()==pin.database_sha256)
    assert current()
    with closing(sqlite3.connect(file.as_uri()+"?mode=ro&immutable=1",uri=True)) as c:
        c.row_factory=sqlite3.Row
        c.execute("PRAGMA query_only=ON")
        c.execute("PRAGMA trusted_schema=OFF")
        assert c.execute("PRAGMA quick_check").fetchone()[0]=="ok"
        yield _ClosedReadStore(c)
    assert current()

async def _verify_b_cold_inherited(cold,retained,authority,receipt):
    """Reopen exact stopped B and observe the matched result in ordinary cognition."""
    from hashlib import sha256
    from socket import socketpair, SOCK_SEQPACKET
    from cold_operator import _open_cold_research
    from continuation_lamq import Transport, _request
    from eva.cognition import learning_origin, session
    from eva.learning.preview_retained_snapshot import _NAME, _load_supervised_retained_file
    from eva.learning.preview_start import _PreviewProfilePin
    from eva.preview_model_transport import MODEL
    from test_cognition_session import assessment

    db=cold/"eva.sqlite"
    assert sha256(db.read_bytes()).hexdigest()==receipt["database_sha256"]
    assert all(not db.with_name(db.name+s).exists() for s in ("-wal","-shm","-journal"))
    rs,ds=cold.stat(),db.stat()
    pin=_PreviewProfilePin(cold,(rs.st_dev,rs.st_ino),(ds.st_dev,ds.st_ino),receipt["owner"])
    retained_sha=json.loads((retained/"closed.json").read_text())["retained_sha256"]
    fd=os.open(retained/_NAME,os.O_RDONLY|os.O_NOFOLLOW)
    left,right=socketpair(type=SOCK_SEQPACKET)
    right.setblocking(False)
    seen=[]
    async def relay():
        loop=asyncio.get_running_loop()
        while data:=await loop.sock_recv(right,256*1024):
            _,path,body=_request(data)
            status=200
            if path=="/v1/models":
                out={"data":[{"id":MODEL,"context_length":8192,"structured_mode":"json_schema",
                              "capabilities":["chat","structured"]}]}
                payload=canonical(out).encode()
            elif path=="/v1/chat/completions":
                wire=json.loads(body)
                packet=json.loads(wire["messages"][-1]["content"])
                context=packet.get("continuation_context") or {}
                match=context.get("matched_comparison")
                if match:
                    seen.append((packet["session"].get("origin"),packet["session"].get("id"),context))
                supported=bool(match and match["status"]=="validated_acquisition_advantage")
                reason=("測定では先行方法がこの課題での獲得に寄与したが、別の観測条件では未検証"
                        if supported else "この調査で確かめた内容を記録する")
                action="finish"
                followup={}
                if supported:
                    followup=dict(question="観測条件が変わると前処理の利点も変わるか？",
                                  goal="別の観測条件で前処理の適用範囲を調べる",
                                  hypothesis="既知の効果は別分布の入力では弱まるかもしれない",
                                  missing="異なる観測系列を扱った閲覧可能な資料")
                    if ("recall" in packet.get("available_actions",[]) and
                            not packet.get("pending_search_review") and
                            not (packet.get("earlier_understanding") or {}).get("goal")):
                        action="recall"
                        followup["search_plan"]={"terms":["series"],"scope":"documents","files":[]}
                    elif (packet.get("budget_phase")=="complete"
                            and packet.get("available_actions")==["recall"]):
                        action="recall"
                        followup["search_plan"]={"terms":["series"],"scope":"documents","files":[]}
                if action=="finish" and supported and packet.get("pending_search_review") and packet.get("sources"):
                    ref=packet["sources"][0]
                    followup.update(source=ref["id"],quote=ref["text"].strip()[:45])
                schema=wire.get("response_format",{}).get("json_schema",{}).get("schema",{})
                plan=assessment(action,reason=reason,**followup)
                # Match the response contract the ordinary runtime actually sent.
                # The free-form choice/reason remains scripted; this supplies no
                # task selection record, data, labels, or evaluator outputs.
                def required_value(rule):
                    if "enum" in rule:
                        return rule["enum"][0]
                    if rule.get("type")=="object":
                        return {k:required_value(rule["properties"][k]) for k in rule["required"]}
                    if rule.get("type")=="array":
                        return []
                    if rule.get("type")=="integer":
                        return rule.get("minimum",0)
                    if rule.get("type")=="boolean":
                        return False
                    return ""
                if schema.get("required"):
                    plan={**{k:v for k,v in plan.items() if k in schema["properties"]},
                          **{k:required_value(schema["properties"][k]) for k in schema["required"] if k not in plan}}
                elif packet.get("budget_phase")=="select":
                    plan={"action":action}
                if match:
                    print("C_WIRE_CONTRACT",packet.get("budget_phase"),action,tuple(plan))
                answer=canonical(plan)
                if wire.get("stream"):
                    chunk={"choices":[{"index":0,"delta":{"content":answer},"finish_reason":"stop"}]}
                    payload=("data: "+canonical(chunk)+"\n\ndata: [DONE]\n\n").encode()
                else:
                    payload=canonical({"choices":[{"message":{"role":"assistant","content":answer},
                                                   "finish_reason":"stop"}]}).encode()
            else:
                status,payload=404,b"{}"
            for frame in (f"H{status}".encode(),b"D"+payload,b"E"):
                await loop.sock_sendall(right,frame)

    model=asyncio.create_task(relay())
    try:
        install=_load_supervised_retained_file(fd,retained_sha,operator_uid=os.geteuid())
        restarted,verify=await _open_cold_research(pin=pin,snapshot_fd=fd,snapshot_sha256=retained_sha,
                         operator_uid=os.geteuid(),current_evaluator=lambda p: authority if p==install.expected else None,
                         transport=Transport(left),research_receipt=receipt["research_receipt"])
        try:
            assert restarted.resumed and verify().method_id==receipt["method_a"]
            assert restarted.store.identity()["id"]==receipt["owner"]
            assert restarted.store.genome()["genome_id"]==receipt["head"]
            event=restarted.store.get("events",receipt["event"])
            assert learning_origin.verify(restarted.store,receipt["event"],event) == (
                None,"learning_event_already_handled_by_parent_session")
            assert restarted.store.get("skills",receipt["skill"])["task"]==receipt["task"]
            assert digest(restarted.evolution.inherited()[receipt["skill"]])==receipt["program_sha256"]
            print("POSITIVE_WITNESS_B_COLD_INHERITED_SAME_SKILL")
            key="outcome-research-matched:"+receipt["research_receipt"].expected.request_sha256
            async with asyncio.timeout(30):
                for _ in range(45):
                    await restarted.tick(wait=True)
                    marker=restarted.store.get("operational",key,{})
                    if marker:
                        c_session=restarted.store.get("operational",marker["turn"],{})
                        if c_session.get("state")=="finished":
                            break
                    await asyncio.sleep(.1)
            assert c_session["state"]=="finished", (c_session.get("reason"),[
                (entry.get("kind"),entry.get("status"),entry.get("schema_rule"))
                for entry in c_session["journal"]],len(seen))
            assert any(entry.get("kind")=="interpretation" and "この課題での獲得に寄与" in entry.get("reason","")
                       for entry in c_session["journal"])
            assert c_session["seed"]["event_id"]==receipt["event"]
            assert c_session["seed"]["table"]==session.OUTCOME_RESEARCH
            assert c_session["reasoning"]["hypothesis"]=="既知の効果は別分布の入力では弱まるかもしれない"
            [probe]=[entry for entry in c_session["journal"] if entry.get("kind")=="retrieval"]
            assert probe["conditions"]["terms"]==["series"] and probe["status"]=="records_retrieved_unassessed", probe
            assert any(entry.get("kind")=="interpretation" and entry.get("citation")=="exact"
                       for entry in c_session["journal"])
            assert any(entry.get("kind")=="retrieval_assessment" and
                       entry.get("status")=="criterion_witnessed_provisional"
                       for entry in c_session["journal"])
            assert c_session["action_calls"]>=1 and c_session["verification_state"]=="not_independently_verified"
            assert {origin for origin,_,_ in seen}=={session.OUTCOME_RESEARCH}
            assert any(context["prior_acquisition"]["skill_id"]==receipt["skill"]
                       and context["matched_comparison"]["status"]=="validated_acquisition_advantage"
                       and context["matched_comparison"]["adoption_allowed"] is False
                       and context["matched_comparison"]["task_choice_compared"] is False
                       for _,_,context in seen)
            from eva.cognition.cold_action_witness import PREFIX
            witness=restarted.store.get("operational",PREFIX+c_session["id"])
            assert witness is not None
            assert witness["action"]=="recall" and witness["event"]==receipt["event"]
            assert witness["intent"] in c_session["completed_intents"]
            assert witness["projection_sha256"]==digest(seen[0][2]["matched_comparison"])
            assert witness["outcome_sha256"]==digest(probe)
            print("POSITIVE_WITNESS_C_ORDINARY_COMPARISON_CONTEXT",len(seen))
        finally:
            await restarted.close()
    finally:
        model.cancel()
        await asyncio.gather(model,return_exceptions=True)
        os.close(fd)
        left.close()
        right.close()


async def active_a_baseline(cold,retained,authority,index,task_key,training,scope):
    from eva.learning.active_incumbent import nominate_active_incumbent
    from eva.learning import Task
    from eva.learning.preview_retained_snapshot import _NAME, _load_supervised_retained_file
    from eva.learning.retained_install_proof import _retained_startup
    from eva.learning.typed_method_dispatch import DispatchRevoked
    from eva.laboratory.guarded_input import bound_source
    from prospective_scope_index import applicability_verifier
    from eva.dsl import node

    closed=json.loads((retained/"closed.json").read_text())
    proof_fd=os.open(retained/_NAME,os.O_RDONLY|os.O_NOFOLLOW)
    try:
        proof=_load_supervised_retained_file(proof_fd,closed["retained_sha256"],operator_uid=os.geteuid())
    finally:
        os.close(proof_fd)
    # Read the exact inherited position before B's run, not a fake later
    # authority or a receipt declared by the candidate. No profile edits.
    dbpath=cold/"matched-factual"/"eva.sqlite"
    with closing(sqlite3.connect(dbpath.as_uri()+"?mode=ro&immutable=1",uri=True)) as db:
        from eva.learning.preview_commit_corroboration import _ClosedReadStore
        db.row_factory=sqlite3.Row
        db.execute("PRAGMA query_only=ON")
        db.execute("PRAGMA trusted_schema=OFF")
        store=_ClosedReadStore(db)
        live=True
        catalog=index
        def verified_live(st,binding):
            return (live and st is store
                    and startup.installed_proof.bind_descendant(st).method_id==binding.method_id)
        resolver=applicability_verifier(read_index=lambda expected:catalog,
                                          checked_components=lambda *_:(),live=verified_live)
        startup=_retained_startup(protected_lookup=lambda ref:proof if ref==proof.link.seal.proof_ref else None,
              current_evaluator=lambda wanted:authority if live and wanted==proof.expected else None,
              verify_applicability=resolver)
        checked=bound_source(lambda:None,store.transaction)
        request=dict(startup=startup,method_id=proof.link.method_id,plan_sha256=proof.link.seal.plan_hash,
                     scope_ref=scope,source_check=checked,timeout_s=15)
        task=Task(task_key,"not sent to worker","nums","num",training,[])
        # Historical guard callbacks may return None on success and raise on
        # refusal. Explicit False is an independent refusal before dispatch.
        with pytest.raises(DispatchRevoked,match="authority_refused") as refused:
            await nominate_active_incumbent(store,task,**{**request,
                "source_check":bound_source(lambda:False,store.transaction)})
        assert str(refused.value.__cause__)=="active_incumbent_source_refused"
        result=await nominate_active_incumbent(store,task,**request)
        assert result.status=="typed_training_nomination"
        assert result.nominee.materialize()["ast"]==node("max","num",node("map","nums",node("input","nums"),
                                                                         node("abs","num",node("item","num"))))
        assert (await nominate_active_incumbent(store,task,**{**request,"scope_ref":digest("outside") })).status==(
                "incumbent_no_proven_applicability")
        incompatible=Task("experience:"+digest("different benign shape"),"","num","num",
                          [[1,1],[2,2],[3,3],[4,4]],[])
        assert (await nominate_active_incumbent(store,incompatible,**request)).status=="incumbent_incompatible_shape"
        with pytest.raises(ValueError,match="training_only"):
            await nominate_active_incumbent(store,replace(task,holdout=training),**request)
        catalog={**index,"entries":[*index["entries"],index["entries"][0]]}
        with pytest.raises(DispatchRevoked,match="ambiguous"):
            await nominate_active_incumbent(store,task,**request)
        catalog=index
        live=False
        with pytest.raises(DispatchRevoked):
            result.nominee.materialize()
        with pytest.raises(DispatchRevoked,match="authority_refused"):
            await nominate_active_incumbent(store,task,**request)
    print("ACTIVE_A_BASELINE_NATIVE_EXACT_NOMINATION",result.status,result.nominee.attempts)
