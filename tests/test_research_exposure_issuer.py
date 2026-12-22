from hashlib import sha256

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.kernel import canonical, digest
from eva.learning.independent_source_custody import Authority
from research_exposure_join import verify
import research_exposure_issuer as target


@pytest.mark.parametrize("fault",[
    None,"untrusted_pin","changed_prescription","started_early","ended_late",
    "no_closure","transfer","stock","reservations","expired","revoked_during_sign","wrong_key",
])
def test_issuance_only_from_exact_preseal_and_joined_review(monkeypatch,fault):
    monkeypatch.setattr(target,"time",lambda:100)
    key=Ed25519PrivateKey.generate()
    pub=key.public_key().public_bytes_raw()
    birth={"owner":"disposable","revision":"r","transfer_sha256":digest("transfer"),
           "public_sha256":sha256(pub).hexdigest()}
    origin={"owner":"disposable","trust_revision":"r"}
    lock={"stopped":1}
    stock={"expires_at":110,"cohort_sha256":digest("a"),"sources_sha256":digest("sources")}
    inventory=("only-exact-unused-slots",)
    preseal={"format":target._PRESEAL, "blind_pool_sha256":digest("pool"),
             "cohort_sha256":stock["cohort_sha256"],"sources_sha256":stock["sources_sha256"],
             "frozen_at":80,"expires_at":120}
    if fault=="expired":
        stock["expires_at"]=99
    if fault=="changed_prescription":
        preseal["cohort_sha256"]=digest("changed")
    seal_raw=canonical(preseal).encode()
    seal_pin=sha256(seal_raw).hexdigest()
    review={k:digest(k) for k in target._TRACES}
    review.update(format=target._REVIEW,preseal_sha256=seal_pin,birth_sha256=digest(birth),
        origin_sha256=digest(origin),lease_sha256=digest(lock),stock_sha256=digest(stock),
        reservations_sha256=digest(inventory),unused_and_nonexposed=fault!="no_closure",
        capture_started_at=79 if fault=="started_early" else 81,
        capture_ended_at=101 if fault=="ended_late" else 99)
    calls=[]
    if fault=="transfer":
        birth["transfer_sha256"]=digest("different transfer")
    if fault=="stock":
        stock["sources_sha256"]=digest("changed")
    if fault=="reservations":
        inventory=("substitute",)

    def sign(data):
        calls.append(data)
        if fault=="revoked_during_sign":
            lock["stopped"]=2
        return (Ed25519PrivateKey.generate() if fault=="wrong_key" else key).sign(data)

    def run():
        review_raw=canonical(review).encode()
        return target.issue(preseal_raw=seal_raw,preseal_pin=seal_pin,
            exposure_raw=review_raw,exposure_pin=sha256(review_raw).hexdigest()
            if fault!="untrusted_pin" else digest("self asserted"),
            birth=birth,report=origin,stopped_lookup=lambda:dict(lock),
            stock=stock,blind_inventory=inventory,authority=Authority(pub,"r"),sign_custody=sign)

    if fault is None:
        assert verify(run(),public=pub,birth=birth,report=origin,lease=lock,
                      stock=stock,blind_inventory=inventory,now=100)
    else:
        with pytest.raises(PermissionError):
            run()
    assert len(calls)==int(fault in {None,"revoked_during_sign","wrong_key"})
