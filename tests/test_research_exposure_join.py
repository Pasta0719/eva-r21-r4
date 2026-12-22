import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from eva.kernel import canonical, digest
import research_exposure_join as target


@pytest.fixture
def fixture():
    signer = Ed25519PrivateKey.generate()
    values = dict(birth={"owner":"fresh","transfer_sha256":digest("transfer")}, report={"owner":"fresh","plan":"fixture"},
                  lease={"database_ino":1}, stock={"expires_at":400}, blind_inventory=(1,2),
                  now=300, public=signer.public_key().public_bytes_raw())
    statement = {k: digest(k) for k in target._EVIDENCE}
    for out, name in (("birth","birth"),("origin","report"),("lease","lease"),
                      ("stock","stock"),("reservations","blind_inventory")):
        statement[out+"_sha256"] = digest(values[name])
    statement.update(format=target.DOMAIN, expires_at=400)

    def sign():
        return canonical({"statement":statement,
                          "signature":signer.sign(canonical(statement).encode()).hex()}).encode()

    return values, statement, sign


@pytest.mark.parametrize("case",["valid","fresh_id","transfer","stop","scope","spent","expiry","signer",
                                  "incomplete","tampered"])
def test_join_signature_bound_to_same_disposable(fixture,case):
    values, statement, sign = fixture
    if case=="incomplete":
        del statement["model_input_history_sha256"]
    raw = sign()
    if case=="fresh_id":
        values["birth"]={"owner":"other"}
    if case=="transfer":
        values["birth"]["transfer_sha256"]=digest("other transfer")
    if case=="stop":
        values["lease"]={"database_ino":2}
    if case=="scope":
        values["stock"]={"expires_at":400,"different":True}
    if case=="spent":
        values["blind_inventory"]=(2,)
    if case=="expiry":
        values["now"]=400
    if case=="signer":
        values["public"]=Ed25519PrivateKey.generate().public_key().public_bytes_raw()
    if case=="tampered":
        raw=raw.replace(digest("shared_history_sha256").encode(),b"0"*64)
    if case=="valid":
        assert target.verify(raw,**values)==digest(target._data_json(raw))
    else:
        with pytest.raises(PermissionError,match="exposure_join_unproved"):
            target.verify(raw,**values)


@pytest.mark.parametrize("change",["none","late_stop","blob","missing"])
def test_host_readback_does_not_accept_lease_lost_during_final_read(
        fixture, tmp_path, monkeypatch, change):
    values, _, sign = fixture
    raw = sign()
    monkeypatch.setattr("wsl_preview._trusted_path",lambda *a:None)
    monkeypatch.setattr(target,"time",lambda:values["now"])
    lease = dict(values["lease"])
    reads = []

    def read(path, *, uid, limit, private):
        assert path == tmp_path/"research-exposure-approval.json"
        assert (uid,limit,private)==(0,4096,True)
        reads.append(path)
        if change=="missing":
            raise FileNotFoundError
        if len(reads)==2:
            if change=="late_stop":
                lease["database_ino"]=99
            if change=="blob":
                return b"replacement"
        return raw

    monkeypatch.setattr(target,"_file_bytes",read)

    def run():
        return target.checked({"state":tmp_path}, stopped_lookup=lambda:dict(lease),
                              **{k:v for k,v in values.items() if k not in {"lease","now"}})

    if change=="none":
        assert run()==digest(target._data_json(raw))
    else:
        with pytest.raises(PermissionError, match="exposure_join_(missing|changed)"):
            run()
