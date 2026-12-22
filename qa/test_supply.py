"""Ordinary Daily cognition and training poll; network and model are fixtures."""
import asyncio
from dataclasses import asdict, replace
import json
from hashlib import sha256
import os
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
import httpx
import pytest

from eva.app import EVA
from eva.cognition.daily_training_nomination import DOMAIN, KIND
from eva.cognition.independent_material import REQUEST
from eva.daily import Daily, LAMQ
from eva.kernel import canonical, digest
from eva.research import public_lane
from daily_protected_adoption import Nomination
from daily_protected_assessment import AssessmentBinding, assess_transfer, retention_commitment
from daily_retention_vault import Vault
from daily_assessment_reservation import DOMAIN as RESERVATION_DOMAIN, FORMAT, assess_reserved
from eva.evolution import Evolution
from eva.laboratory import evaluate_worker
from eva.learning import Task
from eva.learning.daily_protected_receipt import COORDS, DOMAIN as VERDICT_DOMAIN, canonical_receipt
from eva.memory import Store
from test_daily_launch_supply import model_fixture, PROFILES
from test_daily_desktop import SAMPLE, workspace


@pytest.mark.skipif(not hasattr(os, "getuid"), reason="Protected evaluator authority uses POSIX owner and mode checks")
@pytest.mark.parametrize("through_channel", [False, pytest.param(True, marks=pytest.mark.skipif(
    not hasattr(os, "pidfd_open"), reason="Linux credentialed evaluator channel"))])
def test_supply_and_daily_adopts_training_only_nomination_and_reuses_it_after_restart(
        tmp_path, monkeypatch, capsysbinary, through_channel):
    async def run():
        path = workspace(tmp_path)
        inbox = tmp_path / "public-training"
        inbox.mkdir()
        signer = Ed25519PrivateKey.generate()
        pin = signer.public_key().public_bytes_raw().hex()
        daily = Daily(path, protected_training_inbox=inbox, evaluation_signer=pin, fresh_profile=True)
        app = EVA(path / "eva.db", path / "experiments", daily=daily)
        app.resources.pressure = lambda *_: .1
        app.configure(semantic_memory=False, initiative=False)
        daily.configure(app)
        spec, task, _ = PROFILES["identifier-length"]
        app.registry.transports[LAMQ] = httpx.MockTransport(lambda r: model_fixture(r, task))
        background = None
        try:
            await app.registry.refresh()
            daily.permit(True)
            sample = {**SAMPLE[0], "abstract": "River station codes use consistent lengths in these rainfall records."}
            batch = {"epoch": daily.epoch, "query": "river station codes", "at": "fixture",
                     "sources": [public_lane.source(sample)]}
            daily.ingest(app, {"batches": [{**batch, "id": digest(batch)}]})
            daily.permit(False)
            for _ in range(18):
                await app.tick(wait=True)
                if requests := app.store.rows("operational", 4, kind=REQUEST):
                    break
            else:
                raise AssertionError("ordinary cognition did not prepare a dataset")
            _, row = requests[0]
            assert row["required"] == ["training"] and row["resume_when"] == "protected_assessment"
            stamp = int(time.time())
            training = {"format": "eva-observed-examples/1", "split": "training", "schema": spec,
                        "rows": [["A", 1], ["BB", 2], ["CCC", 3], ["DDDD", 4]]}
            offer = {"format": "eva-daily-training-offer/1", "request": row["id"], "owner": row["identity"],
                     "sources": row["sources"], "issued": stamp - 1, "expires": stamp + 300, "training": training}
            file = inbox / (row["id"] + ".training.json")

            def deliver(body, key=signer):
                file.write_text(canonical({"offer": body,
                    "signature": key.sign(DOMAIN + canonical(body).encode()).hex()}), encoding="utf-8")

            directory = path / "evaluation-nominations"
            for refused, key in (({**offer, "holdout": ["not-public"]}, signer),
                                 ({**offer, "training": {**training, "split": "holdout"}}, signer),
                                 (offer, Ed25519PrivateKey.generate())):
                deliver(refused, key)
                await daily.protected_training.poll(app, directory)
                assert not list(directory.iterdir())
            file.unlink()
            delivery=issue(path,inbox,row,training,signer)
            background = asyncio.create_task(daily.material_inbox(app))
            public = directory / (row["id"] + ".json")
            for _ in range(300):
                if public.exists():
                    break
                await asyncio.sleep(.02)
            records = app.store.rows("operational", 4, kind=KIND)
            assert records and public.exists(), records
            value = json.loads(public.read_text(encoding="utf-8"))
            assert value["scope"] == Nomination(**value["nomination"]).commitment
            assert value["status"] == "pending_evaluation"
            assert value["candidate"] == digest(value["nomination"]["program"])
            assert not app.store.rows("experiments", 4)
            assert not app.store.genome()["inherited_skill_ids"]
            assert not app.store.rows("observed_documents", 60)
        finally:
            if background is not None:
                background.cancel()
                await asyncio.gather(background, return_exceptions=True)
            await app.close()

        # Separate stopped-profile fixture. The integration exercises pinned
        # signatures and real scoring, not Windows stop authority or native roles.
        evaluator_root = tmp_path / "custodian"
        evaluator_root.mkdir(mode=0o700)
        scratch = evaluator_root / "scratch"
        scratch.mkdir(mode=0o700)
        learner = Store(path / "eva.db")
        custodian = Store(evaluator_root / "judge.sqlite")
        custodian.path.chmod(0o600)
        try:
            learner.db.backup(custodian.db)
            learner.close()
            learner = None
            from eva.__main__ import main
            from eva.learning.daily_nomination_transfer import decode
            from eva.learning.daily_verdict_transfer import pack
            from PySide6.QtCore import QLockFile
            import sys

            args = ["eva", "--daily", "--data-dir", str(path), "--experiment-dir", str(path / "experiments")]
            db = path / "eva.db"
            before = sha256(db.read_bytes()).hexdigest()
            lock = QLockFile(str(path / "eva.lock"))
            assert lock.tryLock(0)
            try:
                monkeypatch.setattr(sys, "argv", args + ["--export-protected-nomination", row["id"]])
                assert main() == 2
                assert not capsysbinary.readouterr().out
            finally:
                lock.unlock()
            monkeypatch.setattr(sys, "argv", args + ["--export-protected-nomination", "0" * 64])
            assert main() == 2
            assert not capsysbinary.readouterr().out
            monkeypatch.setattr(sys, "argv", args + ["--export-protected-nomination", row["id"]])
            sidecar = path / "eva.db.recovery-required"
            sidecar.write_text("fixture", encoding="utf-8")
            assert main() == 2
            assert not capsysbinary.readouterr().out
            assert sidecar.read_text(encoding="utf-8") == "fixture"
            sidecar.unlink()
            assert main() == 0
            exported = capsysbinary.readouterr().out
            assert sha256(db.read_bytes()).hexdigest() == before
            assert not any((path / ("eva.db" + ext)).exists() for ext in ("-wal", "-shm", "-journal"))
            claim = decode(exported)
            assert claim["request"] == row["id"]
            assert claim["nomination"] == value["nomination"]
            isolated = Evolution(custodian, scratch)
            nomination = Nomination(**claim["nomination"])
            from bound_task import bound_task
            from types import SimpleNamespace
            review_dir,review_key,ledger_path,exposure=delivery
            with sqlite3.connect(ledger_path.as_uri()+"?mode=ro",uri=True) as ledger:
                params=(review_dir,review_key,signer.public_key(),ledger,exposure)
                with pytest.raises(ValueError,match="training_binding_changed"):
                    bound_task(row,replace(nomination,training=nomination.training[::-1]),*params)
                with pytest.raises(ValueError,match="review_or_exposure_changed"):
                    bound_task(row,nomination,*params[:-1],{**exposure,"literal_fields":[literal("private-case-0")]})
                disjoint=bound_task(row,nomination,*params)
            hidden=disjoint.holdout
            binding = AssessmentBinding(trial=digest("sealed-fixture-reservation"), baseline=None,
                retention=retention_commitment(custodian, custodian.genome()),
                **{k: value[k] for k in COORDS - {"trial", "baseline"}})
            roles = {"evaluator_uid": os.getuid(), "learner_uid": os.getuid()+1}
            authority = Ed25519PrivateKey.generate()
            vault_root = evaluator_root / "retention"
            vault_root.mkdir(mode=0o700)
            vault = Vault(vault_root, create=True)
            host = {**roles, "vault": vault, "closed": lambda b: b == binding,
                    "admissible": lambda b, t: b == binding and t == disjoint,
                    "clock": lambda: int(time.time()), "sign": authority.sign,
                    "pinned_public_key": authority.public_key().public_bytes_raw()}
            with pytest.raises(PermissionError, match="request_mismatch"):
                await assess_transfer(isolated, binding, disjoint, exported, approved_request=digest("wrong"), **host)
            with pytest.raises(PermissionError, match="transfer_refused"):
                await assess_transfer(isolated, binding, disjoint,
                    canonical({**claim, "inventory": "invalid"}).encode(), approved_request=row["id"], **host)
            with pytest.raises(PermissionError, match="approval_mismatch"):
                await assess_transfer(isolated, binding, Task(nomination.task, nomination.description,
                    nomination.input_type, nomination.output_type, nomination.training[:-1] + [["other", 5]], hidden),
                    exported, approved_request=row["id"], **host)
            reviewer = Ed25519PrivateKey.generate()
            issued = int(time.time())
            approval = canonical({"format": FORMAT, "request": row["id"], "binding": asdict(binding),
                "nomination_sha256": sha256(exported).hexdigest(), "material_sha256": digest(vars(disjoint)),
                "issued": issued, "expires": issued + 300}).encode()
            reserved_host = {k: v for k, v in host.items() if k != "admissible"}
            reservation = dict(approval=approval, approval_signature=reviewer.sign(RESERVATION_DOMAIN + approval),
                reviewer_key=reviewer.public_key().public_bytes_raw())
            variants = [
                (binding, replace(disjoint, holdout=hidden[::-1]), exported, {}),
                (replace(binding, trial=digest("different-trial")), disjoint, exported, {}),
                (binding, disjoint, exported + b" ", {}),
                (binding, disjoint, exported, {"clock": lambda: issued + 300}),
                (binding, disjoint, exported, {"reviewer_key": host["pinned_public_key"],
                    "approval_signature": authority.sign(RESERVATION_DOMAIN + approval)}),
                (binding, disjoint, exported, {"approval_signature": reviewer.sign(VERDICT_DOMAIN + approval)}),
            ]
            for coordinates, material, candidate, changed in variants:
                with pytest.raises(PermissionError, match="independent_reservation_refused"):
                    await assess_reserved(isolated, coordinates, material, candidate,
                        **{**reserved_host, **reservation, **changed})
            with pytest.raises(RuntimeError, match="scope_changed"):
                await assess_reserved(isolated, binding, disjoint, exported,
                    **{**reserved_host, **reservation, "closed": lambda _: False})
            assert not custodian.get("operational", "daily-protected-assessment:" + binding.trial)
            if through_channel:
                from concurrent.futures import ThreadPoolExecutor
                from daily_assessment_channel import Phase, relay
                from daily_assessment_entry import run as evaluator_entry
                from launch_ready import _channels
                fixtures = tmp_path / "mounted-approval"
                fixtures.mkdir(mode=0o700)
                for name, contents in {
                    "assignment.json": canonical({"binding": asdict(binding), "task": asdict(disjoint),
                       "baseline": None, "learner_uid": roles["learner_uid"]}).encode(),
                    "approval.json": approval, "approval.bin": reservation["approval_signature"],
                    "nomination.json": exported, "reviewer-public.bin": reservation["reviewer_key"],
                    "verdict-public.bin": host["pinned_public_key"], "signer.bin": authority.private_bytes_raw(),
                }.items():
                    (fixtures / name).write_bytes(contents)
                    (fixtures / name).chmod(0o600)
                custodian.close()
                custodian = None
                from eva.learning.daily_profile_lease import assess_while_stopped
                authority_pin = host["pinned_public_key"].hex()
                def with_interference(candidate, held):
                    assert candidate == exported and held()
                    assert not QLockFile(str(path / "eva.lock")).tryLock(0)
                    (path / "eva.db.recovery-required").touch()
                    assert not held()
                    return b"no-result"
                with pytest.raises(PermissionError, match="changed_during_assessment"):
                    assess_while_stopped(db, path / "experiments", row["id"],
                                         pinned_key=authority_pin, transport=with_interference)
                assert sha256(db.read_bytes()).hexdigest() == before
                (path / "eva.db.recovery-required").unlink()
                results = []
                def while_locked(candidate, stopped):
                    assert candidate == exported and stopped()
                    assert not QLockFile(str(path / "eva.lock")).tryLock(0)
                    parent, peer = _channels()
                    pidfd = os.pidfd_open(os.getpid())
                    def child():
                        with peer:
                            evaluator_entry(peer, fixtures, evaluator_root, vault_root)
                    try:
                        with parent, ThreadPoolExecutor(1) as pool:
                            future = pool.submit(child)
                            phase = Phase(row["id"], {k: getattr(binding, k) for k in COORDS},
                                host["pinned_public_key"], stopped, host["clock"])
                            try:
                                verdict = relay(parent, phase, role=(os.getpid(), os.getuid(), os.getgid()),
                                                pidfd=pidfd, until=time.monotonic()+20)
                            finally:
                                future.result(timeout=20)
                    finally:
                        os.close(pidfd)
                    assert stopped()
                    results.append(verdict)
                    return verdict
                result = assess_while_stopped(db, path / "experiments", row["id"],
                                              pinned_key=authority_pin, transport=while_locked)
                assert result["status"] == "adopted"
                wire, = results
            else:
                wire = await assess_reserved(isolated, binding, disjoint, exported, **reserved_host, **reservation)
            assert not any(sample.encode() in wire for sample, _ in hidden)
            envelope = json.loads(wire)
            signed, signature = envelope["receipt"].encode(), bytes.fromhex(envelope["signature"])
            assert json.loads(signed)["outcome"]["decision"] == "passed"
            handoff = tmp_path / "verdict.json"
            handoff.write_bytes(wire)
            args += ["--apply-protected-verdict", str(handoff), "--protected-verdict-signer"]
            authority_pin = authority.public_key().public_bytes_raw().hex()
            monkeypatch.setattr(sys, "argv", args + [authority_pin])
            lock = QLockFile(str(path / "eva.lock"))
            assert lock.tryLock(0)
            try:
                assert main() == 2
            finally:
                lock.unlock()
            monkeypatch.setattr(sys, "argv", args + [pin])
            assert main() == 2
            monkeypatch.setattr(sys, "argv", args + [authority_pin])
            handoff.write_bytes(pack(digest("wrong-request"), signed, signature))
            assert main() == 2
            handoff.write_bytes(wire[:-1])
            assert main() == 2
            stale = canonical_receipt(json.loads(signed)["outcome"], {k: getattr(binding, k) for k in COORDS},
                                      issued=stamp - 600, expires=stamp - 300)
            handoff.write_bytes(pack(row["id"], stale, authority.sign(VERDICT_DOMAIN + stale)))
            assert main() == 2
            handoff.write_bytes(wire)
            if not through_channel:
                assert main() == 0
            assert main() == 2
            learner = Store(path / "eva.db")
            assert learner.get("operational", row["session"])["state"] == "ready"
            assert learner.get("operational", KIND + ":" + row["id"])["status"] == "protected_assessment_adopted"
            assert not learner.rows("experiments", 4)
            for x, _ in hidden:
                assert x.encode() not in signed and x.encode() not in exported
        finally:
            if learner is not None:
                learner.close()
            if custodian is not None:
                custodian.close()

        reboot = Store(path / "eva.db")
        try:
            from types import SimpleNamespace
            legacy = Daily(path)
            with pytest.raises(PermissionError):
                legacy.configure(SimpleNamespace(store=reboot))
            wrong_pin = Ed25519PrivateKey.generate().public_key().public_bytes_raw().hex()
            with pytest.raises(PermissionError):
                Daily(path, protected_training_inbox=inbox, evaluation_signer=wrong_pin).configure(SimpleNamespace(store=reboot))
            reopened = Evolution(reboot, path / "experiments")
            skills = reopened.inherited()
            skill_id, = skills
            assert reboot.identity()["id"] == row["identity"]
            assert reboot.get("skills", skill_id)["protected_regression_ref"] == sha256(signed + signature).hexdigest()
            measured, = await evaluate_worker([skills[skill_id]], ["restarted"], skills, path / "experiments")
            assert measured["outputs"] == [9]
        finally:
            reboot.close()

    asyncio.run(run())
import sqlite3
from daily_training_supply import supply
from eva.cognition.daily_wire_exposure import CHECK,FORMAT as WIRE_FORMAT,literal

def issue(path,inbox,row,training,issuer):
    reviewer=Ed25519PrivateKey.generate()
    root=path.parent/"reviewer"
    root.mkdir()
    ledger_path=root.parent/"delivery.sqlite"
    db=sqlite3.connect(ledger_path)
    public=path/"evaluation-requests.json"
    public_lane.publish(public,{"format":"eva-evaluation-requests/1","requests":[row]})
    exposure={"format":WIRE_FORMAT,"identity":row["identity"],"requests":[row["id"]],"calls":2,
              "head":digest("fixture"),"literal_fields":[literal("other")],"seen":[]}
    work=path.parent/"evaluator"
    work.mkdir()
    def put(name,data):
        raw=canonical(data).encode()
        (work/name).write_bytes(raw)
        return {"file":name,"sha256":sha256(raw).hexdigest()}
    records={}
    for k,inputs in {"training":[x for x,y in training["rows"]],
            "holdout":["private-case-"+str(i) for i in range(4)],"replay":["unseen-replay"]}.items():
        records[k]=put(k+".json",{"format":"eva-daily-evaluator-records/1","origin":"independent-"+k,
            "inputs":inputs,"split":k})
    policy={**training["schema"],"format":"eva-daily-material-author-policy/1",
        "reference":"ascii-identifier-length/1","research_sources":row["sources"],
        "records":records,"exposure_inventory":{**put("exposure.json",exposure),"kind":WIRE_FORMAT}}
    pin=put("policy.json",policy)["sha256"]
    def run():
        return supply(public,root,inbox,db,issuer,reviewer.public_key(),workspace=work,
            policies=[(work/"policy.json",pin)])[row["id"]]
    assert run()=="review_required"
    assert not list(inbox.iterdir())
    pending=json.loads(next(work.glob("*.unsigned.json")).read_bytes())
    assert pending["receipt"]["state"]=="unsigned"
    draft=pending["draft"]
    hidden=draft["material"]["holdout"]["rows"]
    assert draft["material"]["training"]==training
    approval={"format":"eva-daily-reviewed-material/1","identity":row["identity"],"request":row["id"],
        "candidate_sha256":sha256(canonical(draft).encode()).hexdigest(),"decision":"approve_independent_material"}
    envelope={"draft":draft,"approval":approval,"signature":reviewer.sign(canonical(approval).encode()).hex()}
    file=root/(row["id"]+".review.json")
    public_lane.publish(file,envelope)
    inventory=path/"evaluation-exposure.json"
    public_lane.publish(inventory,{**exposure,"literal_fields":[literal(hidden[0][0])]})
    assert run()=="review_required"
    public_lane.publish(inventory,exposure)
    public_lane.publish(file,{**envelope,"signature":"0"*128})
    assert run()=="review_required"
    public_lane.publish(file,envelope)
    assert run()=="delivered"
    output=inbox/(row["id"]+".training.json")
    original=output.read_bytes()
    assert b"private-case" not in original and b"holdout" not in original and b"unseen-replay" not in original
    assert run()=="delivered" and original==output.read_bytes()
    assert db.execute("SELECT count(*) FROM delivery").fetchone()[0]==1
    db.close()
    return root,reviewer.public_key(),ledger_path,exposure


