import asyncio
import json
import pytest

from eva.app import EVA
from eva.cognition import session, research_trial
from eva.learning import research_submission as handoff
from eva.learning.protected_outcome_inspection import EvaluatorScope
from stopped_research_intake import prepare_from_stopped_profile
from post_cold_evidence import ReadOnlySnapshot
from test_cognition_session import assessment, import_file
from test_inquiry_phases import server
from test_prompt_budget import attach


def test_normal_tick_persists_paired_real_worker_measurement(tmp_path,monkeypatch):
    async def go():
        seen=[]
        wire_debug=[]
        sentinel="PRIVATE_EVAL_LABEL_314159"

        def answer(req):
            raw=json.loads(req.content)
            packet=json.loads(raw["messages"][-1]["content"])
            wire_debug.append((list(packet), packet.get("calculation_mode"), packet.get("available_actions"), packet.get("cognition_stage"), sentinel in json.dumps(raw)))
            assert sentinel not in json.dumps(raw)
            if packet.get("cognition_stage")=="calculate":
                [ref]=[v["id"] for v in packet["variables"] if v["id"].endswith(".series")]
                seen.append("plan")
                return server({"steps":[{"op":"map/abs","args":[ref]},{"op":"median","args":["@1"]}],
                               "baseline_steps":[{"op":"reverse","args":[ref]},{"op":"map/abs","args":["@1"]},
                                                 {"op":"sort","args":["@2"]},{"op":"median","args":["@3"]}]})
            for row in packet.get("recent_outcomes",[]):
                if row.get("paired_research"):
                    seen.append("model_saw_research")
                    return server(assessment("finish"))
            assert "calculate" in packet["available_actions"]
            assert packet["calculation_mode"]["scope"]=="same_admitted_inputs_no_adoption"
            seen.append("reason")
            return server(assessment("calculate",calculation_goal="Compare two methods over observed sensor readings"))

        def open_app():
            app=EVA(tmp_path/"eva.db",tmp_path/"lab",autonomous_research=True)
            backend=attach(app,answer,maximum=6144)
            app.configure(initiative=False,semantic_memory=False,background_reasoning=False)
            app.resources.pressure=lambda *_:.1
            return app,backend

        app,b=open_app()
        try:
            await import_file(app,tmp_path,"sensor-readings.json",json.dumps({"series":[2,4,6]}))
            await import_file(app,tmp_path,"protected-held.json",json.dumps({
                "format":"eva-observed-examples/1","schema":{"dataset":"protected-holdout","context":"isolated",
                    "criterion":"holdout only","input_type":"text","output_type":"text"},
                 "split":"holdout","rows":[[sentinel,sentinel]]}))
            original=(app.store.self_state()["identity"],app.store.genome())
            app.configure(background_reasoning=True)
            for _ in range(7):
                await app.tick(wait=True)
                if "model_saw_research" in seen:
                    break
            assert seen == ["reason","plan","model_saw_research"], (wire_debug, [(r["state"],[(j["kind"],j.get("status")) for j in r["journal"]]) for _,r in session.rows(app.store)])
        finally:
            await app.close()
            await b.close()
        app,b=open_app()
        try:
            assert (app.store.self_state()["identity"],app.store.genome())==original
            [m]=[j for _,r in session.rows(app.store) for j in r["journal"] if "paired_research" in j]
            p=m["paired_research"]
            assert m["outputs"]==[4] and p["equal_outputs"]==p["cases"]==1
            assert p["candidate_steps"] < p["baseline_steps"]
            assert p["correctness"]=="not_independently_evaluated" and p["adoption"]=="not_attempted"
            assert not app.store.rows("skills",1)
            from eva.cognition import development_records as growth
            from eva.kernel import digest
            [(ref, header)] = app.store.rows("operational", 10, kind=growth.KIND)
            assert growth.measured_experience(app.store, ref) == p
            assert growth.measured_experience(app.store, ref, expected_entry_digest=digest("mismatched snapshot")) is None
            assert header["owner"] == original[0]["id"]
            assert header["genome_at_observation"] == original[1]["genome_id"]
            assert "outputs" not in header and sentinel not in json.dumps(header)
            for changed in (
                {**header, "evidence": growth.Evidence.INDEPENDENT_DECISION},
                {**header, "format": "eva-development-experience/99"},
                {**header, "owner": "34f34a27-8274-4d37-8ec0-993af96c3181"},
                {**header, "entry_digest": digest("different ordinary journal")},
            ):
                fake = growth.PREFIX + digest(changed)
                app.store.put("operational", fake, changed)
                assert growth.measured_experience(app.store, fake) is None
                app.store.delete("operational", fake)
            assert not app.store.db.in_transaction
            receipt_orig = app.store.get("operational", header["receipt"])
            for patch in ({"output_hash": digest("different measured output")},
                          {"journal_size": receipt_orig["journal_size"]-1}):
                app.store.put("operational", header["receipt"], {**receipt_orig, **patch})
                assert growth.measured_experience(app.store, ref) is None
            app.store.put("operational", header["receipt"], receipt_orig)
            session_orig = app.store.get("operational", header["session"])
            app.store.put("operational", header["session"],
                          {**session_orig, "journal": session_orig["journal"][:receipt_orig["journal_size"]-1]})
            assert growth.measured_experience(app.store, ref) is None
            app.store.put("operational", header["session"], session_orig)
            assert growth.measured_experience(app.store, ref) == p
            [key]=[key for key,_ in app.store.rows("operational",10,kind=handoff.KIND)]
            wire=handoff.read_pending(app.store,key)
            proposed=handoff.decode(wire)
            assert "sensor-readings" not in wire and "PRIVATE_EVAL" not in wire
            assert "series" not in wire and "holdout" not in wire and "adoption" not in wire
            from eva.learning.method_selection_binding import bind_research, bind, BindingError
            from eva.kernel import digest
            plan_digest = digest(proposed["plan"])
            reviewed = digest([handoff.WIRE,wire])
            selection = bind_research(app.store,key,plan_digest,pinned_submission_sha256=reviewed)
            assert selection.materialize(app.store)==proposed["plan"]
            with pytest.raises(BindingError,match="identifier"):
                bind(app.store,key,plan_digest)
            with pytest.raises(BindingError,match="origin_changed"):
                bind_research(app.store,key,plan_digest,pinned_submission_sha256=digest("another receipt"))
            with pytest.raises(BindingError,match="plan_changed"):
                bind_research(app.store,key,digest("a different plan"),pinned_submission_sha256=reviewed)
            from eva.kernel import canonical, digest
            assert handoff.coordinates(wire,owner=proposed["owner"],parent=proposed["evaluated_parent"],
                    epoch=proposed["pointer_epoch"],plan_sha256=digest(proposed["plan"]))
            with pytest.raises(PermissionError,match="scope_mismatch"):
                handoff.coordinates(wire,owner=proposed["owner"],parent=proposed["evaluated_parent"],
                        epoch=proposed["pointer_epoch"]+1,plan_sha256=digest(proposed["plan"]))
            with pytest.raises(ValueError,match="wire_shape"):
                handoff.decode(canonical({**proposed,"adoption_allowed":True}))
            # Exercise the stopped-profile importer with real VM-independent
            # SQLite readonly pin/digest checks. The mount flag alone is
            # simulated: cloud does not establish WSL's physical RO mount.
            import os, sqlite3
            from contextlib import closing
            from hashlib import sha256
            from types import SimpleNamespace
            import stopped_research_intake as intake
            directory=tmp_path/"protected-copy"
            directory.mkdir(mode=0o700)
            dbfile=directory/"eva.sqlite"
            from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
            from eva.learning.independent_source_custody import Authority
            from eva.learning.local_custodian_trust import configure_trusted_local_custodian
            from eva.learning.preview_commit_corroboration import _ClosedReadStore
            public = Ed25519PrivateKey.generate().public_key().public_bytes_raw()
            revision = configure_trusted_local_custodian(app.store, public)
            authority = Authority(public, revision)
            with closing(sqlite3.connect(dbfile)) as copied:
                app.store.db.backup(copied)
            with closing(sqlite3.connect(dbfile.as_uri()+"?mode=ro&immutable=1",uri=True)) as reader:
                reader.row_factory = sqlite3.Row
                reader.execute("PRAGMA query_only=ON")
                origin = _ClosedReadStore(reader)
                def report(selected=key, trust=authority, live=lambda:True):
                    return intake.read_proposal_coordinates(origin, selected,
                        pinned_custodian=trust,stop_lease=live)
                assert report() == {"owner":proposed["owner"],"parent":proposed["evaluated_parent"],
                    "epoch":proposed["pointer_epoch"],"submission_key":key,"plan":plan_digest,
                    "submission_sha256":reviewed,"trust_revision":revision,"recovery_era":None}
                from research_origin_report import INVENTORY, checked_report, request
                lease = {"format":"eva-preview-warm-stopped/1","profile_dev":0,
                         "profile_ino":0,"database_dev":0,"database_ino":0}
                query = {"format":INVENTORY,"owner":proposed["owner"],"trust_revision":revision,
                         "custodian_hex":public.hex(),"lease":lease}
                assert request(canonical(query).encode()) == query
                result = intake.read_proposal_inventory(origin,query,pinned_custodian=authority,
                                                         stop_lease=lambda:True)
                assert checked_report(canonical(result).encode(),query) == result
                assert result["items"] == [{"submission_key":key,"submission_sha256":reviewed,
                                            "plan":plan_digest}]
                with pytest.raises(PermissionError,match="bad_inventory"):
                    checked_report(canonical({**result,"items":result["items"]*2}).encode(),query)
                with pytest.raises(PermissionError,match="bad_inventory"):
                    checked_report(canonical({**result,"request_sha256":digest("different")}).encode(),query)
                with pytest.raises(PermissionError,match="stop_lease_lost"):
                    intake.read_proposal_inventory(origin,query,pinned_custodian=authority,
                                                   stop_lease=iter((True,False)).__next__)
                with pytest.raises(PermissionError,match="bad_request"):
                    request(canonical({**query,"submission_key":key}).encode())
                with pytest.raises(PermissionError,match="missing_provenance"):
                    report(handoff.PREFIX+digest("nonexistent pending proposal"))
                with pytest.raises(PermissionError,match="custody_changed"):
                    report(trust=Authority(public,"wrong revision"))
                with pytest.raises(PermissionError,match="stop_lease_lost"):
                    report(live=iter((True,False)).__next__)
            dbfile.chmod(0o600)
            root, db=directory.stat(), dbfile.stat()
            pin=ReadOnlySnapshot(directory,(root.st_dev,root.st_ino),
                                 (db.st_dev,db.st_ino), sha256(dbfile.read_bytes()).hexdigest())
            scope=EvaluatorScope(proposed["owner"],proposed["evaluated_parent"],proposed["pointer_epoch"],
                                 None,*(digest("synthetic control "+str(i)) for i in range(4)),
                                 digest(proposed["plan"]),digest("applicability"),digest("manifest"))
            base=dict(gate=None,approval=None,operator_scope=scope,operator_policy_sha256=scope.policy_sha256,
                      pinned_submission_sha256=handoff.coordinates(wire,owner=scope.owner,
                          parent=scope.evaluated_parent,epoch=scope.pointer_epoch,plan_sha256=scope.plan_sha256),
                      resolve_external_evaluator=lambda _: pytest.fail("Unapproved scope cannot resolve authority"))
            with pytest.raises(PermissionError,match="preflight_required"):
                prepare_from_stopped_profile(pin,key,stop_lease=lambda:False,**base)
            assert not os.statvfs(directory).f_flag & os.ST_RDONLY
            with pytest.raises(PermissionError,match="not_readonly"):
                prepare_from_stopped_profile(pin,key,stop_lease=lambda:True,**base)
            original_match=intake.prepare_scoped_research_request
            def verify_received(raw,*a,**kw):
                assert raw==wire
                return original_match(raw,*a,**kw)
            with monkeypatch.context() as mp:
                mp.setattr(os,"fstatvfs",lambda _:SimpleNamespace(f_flag=os.ST_RDONLY))
                mp.setattr(intake,"prepare_scoped_research_request",verify_received)
                assert prepare_from_stopped_profile(pin,key,stop_lease=lambda:True,**base) is None
                assert intake.scoped_forward_origin(pin,key,stop_lease=lambda:True,
                    independent_comparison_sha256=digest("unapproved comparison"),**base) is None
            assert set(p.name for p in directory.iterdir())=={"eva.sqlite"}
            assert sha256(dbfile.read_bytes()).hexdigest()==pin.database_sha256
            from eva.cognition.experience_context import select
            sid=next(key for key,r in session.rows(app.store) if any("paired_research" in j for j in r["journal"]))
            prior,_=select(app.store,"Different local investigation",mode="activity",
                           event={"related_memory_ids":[sid]},strict=True)
            receipt=next((d["details"].get("方法の比較（探索のみ・未採用）") for d in prior
                          if d["details"].get("方法の比較（探索のみ・未採用）")),None)
            assert receipt==p, prior
            assert any(any(source["id"] == ref for source in card["refs"]) for card in prior)
            app.store.delete("operational", ref)
            absent, _ = select(app.store,"Different local investigation",mode="activity",
                              event={"related_memory_ids":[sid]},strict=True)
            assert not any("方法の比較（探索のみ・未採用）" in card["details"] for card in absent)
            legacy_index=receipt_orig["journal_size"]-1
            legacy_journal=list(session_orig["journal"])
            legacy_journal[legacy_index]={k:v for k,v in legacy_journal[legacy_index].items()
                                          if k!=growth.JOURNAL_FIELD}
            app.store.put("operational", header["session"], {**session_orig, "journal":legacy_journal})
            assert growth.legacy_experience(app.store, sid, header["receipt"],
                                            digest(legacy_journal[legacy_index])) == p
            app.store.put("operational", header["receipt"], {**receipt_orig, "output_hash":digest("corrupt")})
            assert growth.legacy_experience(app.store, sid, header["receipt"],
                                            digest(legacy_journal[legacy_index])) is None
            app.store.put("operational", header["receipt"], receipt_orig)
            app.store.put("operational", header["session"], session_orig)
            app.store.put("operational", ref, header)
            assert research_trial.experience_projection(app.store,
                {**m,"session_id":sid,"paired_research":{**p,"correctness":"independently_verified"}},
                m["provenance"]) is None
            source=m["provenance"][0]["document_id"]
            record=app.store.get("observed_documents",source)
            app.store.put("observed_documents",source,{**record,"cognition_reply_request":"scoped"})
            assert handoff.read_pending(app.store,key) is None
            assert growth.measured_experience(app.store, ref) is None
            with pytest.raises(BindingError,match="origin_changed"):
                selection.materialize(app.store)
            after,_=select(app.store,"Different local investigation",mode="activity",
                           event={"related_memory_ids":[sid]},strict=True)
            assert not any("方法の比較（探索のみ・未採用）" in c["details"] or
                           c["details"].get("実測")==[4] for c in after)
        finally:
            await app.close()
            await b.close()
    asyncio.run(go())


@pytest.mark.parametrize("variation,reason",[
    ("different_refs","research_pair_unmatched_scope"),
    ("different_output","research_pair_unmatched_scope"),
    ("identical","research_pair_identical_programs"),
])
def test_match_validation(variation,reason):
    from eva.cognition.session_batch import compile_cases
    first={"op":"median","args":["S1.series"]}
    other={
        "different_refs":{"op":"median","args":["S2.series"]},
        "different_output":{"op":"lt","args":["@1","@1"]},
        "identical":first
    }[variation]
    request={"steps":[first],"baseline_steps":[first,other] if variation=="different_output" else [other]}
    with pytest.raises(ValueError,match=reason):
        research_trial.compile_pair(compile_cases,session.format_program,request,
            {"S1.series":("nums",[2,4,6]),"S2.series":("nums",[1,3,7])},{},{},{},{},
            {"S1":{"sha256":"a","line":1},"S2":{"sha256":"b","line":2}})


def test_worker_inconsistency_cannot_become_match():
    a={"outputs":[4],"steps":[4]}
    b={"outputs":[4],"steps":[5]}
    with pytest.raises(ValueError,match="not_reproducible"):
        research_trial.summarize([a,b],[a,a],1)


@pytest.mark.parametrize("delete",[False,True])
def test_changed_session_during_planning_is_not_restored(tmp_path,delete):
    async def go():
        changed=[]
        def answer(req):
            packet=json.loads(json.loads(req.content)["messages"][-1]["content"])
            if packet.get("cognition_stage")=="calculate":
                if not changed:
                    ref=packet["variables"][0]["id"]
                    [(_,live)]=session.rows(app.store)
                    if delete:
                        app.store.delete("operational",live["id"])
                    else:
                        session.save(app.store,live,state="paused",reason="test_concurrent_pause",
                                     stage="reason",pending=None,inference_inflight=None)
                    changed.append(live["id"])
                    return server({"steps":[{"op":"median","args":[ref]}],
                                   "baseline_steps":[{"op":"median","args":[ref]},
                                                     {"op":"abs","args":["@1"]}]})
                return server(assessment("wait"))
            return server(assessment("calculate",calculation_goal="compare two observed methods"))
        app=EVA(tmp_path/"eva.db",tmp_path/"lab",autonomous_research=True)
        backend=attach(app,answer,maximum=6144)
        app.configure(initiative=False,semantic_memory=False,background_reasoning=False)
        app.resources.pressure=lambda *_:.1
        try:
            await import_file(app,tmp_path,"sensor.json",'{"series":[2,4,6]}')
            app.configure(background_reasoning=True)
            for _ in range(6):
                await app.tick(wait=True)
                if changed:
                    break
            [sid]=changed
            got=app.store.get("operational",sid)
            if delete:
                assert got is None
            else:
                assert got["state"]=="paused" and got["reason"]=="test_concurrent_pause"
                assert not any("paired_research" in j or j["kind"]=="validated_plan" for j in got["journal"])
        finally:
            await app.close()
            await backend.close()
    asyncio.run(go())
