"""Crypto/shape tests only: fixture signatures never qualify a method."""
from contextlib import closing
from dataclasses import asdict, replace
import time

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.kernel import canonical, digest, uid
from eva.learning import independent_method_outcome_receipt as outcome, proposal_methods
from eva.learning.local_custodian_trust import configure_trusted_local_custodian
from eva.learning.typed_method_inheritance import configure_local, SLOT
from eva.memory import Store, TYPED_METHOD_LOCAL_CONTROL


def fixture(store):
    custodian, evaluator = Ed25519PrivateKey.generate(),Ed25519PrivateKey.generate()
    revision=configure_trusted_local_custodian(store,custodian.public_key().public_bytes_raw())
    configure_local(store,True)
    owner=store.identity()["id"]
    head=store.genome()["genome_id"]
    epoch=store.genome_pointer_epoch(owner,head)
    admission=store.get("operational",TYPED_METHOD_LOCAL_CONTROL)["epoch"]
    plan=proposal_methods.propose("nums","num",require=("element_unary","whole_unary"))[0]
    authority=outcome.EvaluatorAuthority(evaluator.public_key().public_bytes_raw(),uid(),outcome.ROLE)
    bindings={key:digest(["synthetic crypto fixture",key]) for key in (
        "source_manifest_ref","study_protocol_id","assessment_protocol_id","protocol_precommit","intent_hash",
        "applicability_sha256","frozen_measurement_binding_sha256","measurement_sha256",
        "evaluator_policy_sha256","comparison_evidence_manifest_sha256")}
    expected=outcome.ExpectedOutcome(owner,head,epoch,None,bindings.pop("source_manifest_ref"),revision,
                                    admission,plan_hash=digest(plan),**bindings)
    current=int(time.time())
    claim={**asdict(expected),"type":outcome.DOMAIN,"decision":outcome.DECISION,
           "evaluator_role":outcome.ROLE,"evaluator_revision":authority.revision,
           "issued_at":current-1,"expires_at":current+60}
    return (custodian,evaluator), authority, plan, expected, claim


def test_pinned_crypto_and_bounded_schema_never_install(tmp_path):
    with closing(Store(tmp_path/"receipt.db")) as store:
        keys, authority, plan, expected, claim=fixture(store)
        before=store.db.serialize()
        raw=canonical(claim).encode()
        def verify(wire=raw, *, signer=keys[1], sig=None, pin=authority, context=expected, selected=plan):
            def trust():
                assert store.db.in_transaction
                return pin
            return outcome.verify_external_receipt(store,wire,signer.sign(wire) if sig is None else sig,
                    expected=context,selected_plan=selected,current_evaluator=trust)

        assert type(verify()) is outcome.VerifiedReceipt
        assert verify(sig=bytes(64)) is None
        assert verify(signer=keys[0]) is None
        assert verify(pin=None) is None
        assert verify(pin=replace(authority,revision=uid())) is None
        assert verify(pin=replace(authority,role="source_custodian")) is None
        assert verify(pin=replace(authority,public_key=keys[0].public_key().public_bytes_raw()),signer=keys[0]) is None
        assert verify(raw+b" ") is None
        assert verify(raw[:-1]+b',"issued_at":1}') is None
        assert verify(raw+b" "*(outcome.MAX_RECEIPT_BYTES+1)) is None
        assert verify(canonical({**claim,"extra":1}).encode()) is None
        assert verify(canonical({**claim,"parent_pointer_epoch":False}).encode()) is None
        assert verify(canonical({**claim,"type":"eva-independent-source-custody/1"}).encode()) is None
        assert verify(canonical({**claim,"decision":"evaluation_only"}).encode()) is None
        assert verify(canonical({**claim,"issued_at":1,"expires_at":2}).encode()) is None
        assert verify(canonical({**claim,"expires_at":claim["issued_at"]+outcome.MAX_LIFETIME_SECONDS+1}).encode()) is None
        assert verify(canonical({**claim,"issued_at":claim["expires_at"],"expires_at":claim["expires_at"]+1}).encode()) is None
        for field in ("plan_hash","source_manifest_ref","measurement_sha256","evaluator_policy_sha256",
                      "protocol_precommit","assessment_protocol_id","comparison_evidence_manifest_sha256",
                      "frozen_measurement_binding_sha256","applicability_sha256"):
            assert verify(canonical({**claim,field:"a"*64}).encode()) is None
        assert verify(context=replace(expected, measurement_sha256="c"*64)) is None
        assert verify(selected={**plan,"raw_code":"do not execute"}) is None
        assert store.db.serialize()==before and SLOT not in store.genome()


def test_revocation_reset_and_official_restore_do_not_validate_old_receipt(tmp_path):
    path=tmp_path/"receipt.db"
    with closing(Store(path)) as store:
        keys, authority, plan, expected, claim=fixture(store)
        raw=canonical(claim).encode()
        signature=keys[1].sign(raw)
        def verify(origin, read=lambda:authority):
            return outcome.verify_external_receipt(origin,raw,signature,expected=expected,
                                                   selected_plan=plan,current_evaluator=read)
        calls=iter((authority,None))
        assert verify(store,lambda:next(calls)) is None
        assert verify(store)
        store.backup()
    path.with_name(path.name+".recovery-required").touch()
    with closing(Store(path)) as recovered:
        assert not verify(recovered)
    with closing(Store(tmp_path/"revocation.db")) as store:
        keys, authority, plan, expected, claim=fixture(store)
        raw=canonical(claim).encode()
        signature=keys[1].sign(raw)
        assert verify(store)
        configure_trusted_local_custodian(store,None)
        assert not verify(store)
        configure_trusted_local_custodian(store,keys[0].public_key().public_bytes_raw())
        assert not verify(store)
        assert SLOT not in store.genome()
