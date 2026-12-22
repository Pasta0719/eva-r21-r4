"""Pre-start dispatch, independent trust pin and fail-closed partial intake."""
import os
from hashlib import sha256

import pytest

import research_founder_capture as capture
import research_formal_signature_publish as publish
import wsl_preview as cli


def test_independent_policy_provision_is_exact_nonreplacing_and_precedes_draw(tmp_path, monkeypatch):
    import deployment_material
    from research_formal_a_author import _POLICY
    import research_formal_prepare as prepare

    state=tmp_path/"state"
    private=tmp_path/"private"
    state.mkdir(mode=0o700)
    for name in ("trial", "trial-inputs", "drafts"):
        (private/name).mkdir(mode=0o700,parents=True)
    cfg={"state":state,"private":private}
    monkeypatch.setattr(prepare,"_fresh",lambda c, fd, **phase: {"owner":"synthetic"} if c==cfg and fd==42 else None)
    # Simulate only the custody UID on the cloud. Keep the real O_EXCL,
    # fd-relative readback, permissions, and publication checks.
    monkeypatch.setattr(publish,"_file_bytes",lambda path,*,uid,**k:
                        deployment_material._file_bytes(path,uid=os.getuid(),**k))
    monkeypatch.setattr(publish,"_read",lambda p,limit,**k: deployment_material._file_bytes(p,uid=os.getuid(),limit=limit,**k))
    expected=sha256(_POLICY).hexdigest().encode("ascii")
    with pytest.raises(PermissionError,match="generation_policy_unapproved"):
        prepare.install_approved_policy(cfg,b"0"*64+b"\n",lock_fd=42)
    with pytest.raises(PermissionError,match="approval_expected"):
        prepare.install_approved_policy(cfg,expected,lock_fd=42)
    marker=state/capture.A_POLICY_PIN
    assert not marker.exists()
    prepare.install_approved_policy(cfg,expected+b"\n",lock_fd=42)
    assert marker.read_bytes()==expected
    assert marker.stat().st_mode & 0o777==0o600
    before=marker.stat().st_ino
    prepare.install_approved_policy(cfg,expected+b"\n",lock_fd=42)
    assert marker.read_bytes()==expected and marker.stat().st_ino==before
    marker.write_bytes(b"0"*64)
    with pytest.raises(PermissionError,match="policy_pin_changed"):
        prepare.install_approved_policy(cfg,expected+b"\n",lock_fd=42)
    assert marker.read_bytes()==b"0"*64


def test_cli_passes_native_lock_and_does_not_launch_or_issue_placement(tmp_path, monkeypatch, capsys):
    cfg={"state":tmp_path}
    monkeypatch.setattr(cli, "os", __import__("types").SimpleNamespace(
        getuid=lambda:0, geteuid=lambda:0, close=os.close))
    monkeypatch.setattr(cli, "_config", lambda:cfg)
    monkeypatch.setattr(cli, "_bootstrap", lambda *a:None)
    monkeypatch.setattr(cli, "_bound_cfg", lambda *a:None)
    monkeypatch.setattr(cli, "_preflight", lambda *a:None)
    from eva.learning import preview_operator_host
    monkeypatch.setattr(preview_operator_host, "_native_users", lambda:True)
    monkeypatch.setattr(cli, "_locked_phase", lambda *a:os.open("/dev/null",os.O_RDONLY))
    calls=[]
    def issue(actual, *, lock_fd):
        assert actual is cfg and os.fstat(lock_fd)
        calls.append("preseal")
    monkeypatch.setattr(publish, "publish_reviewed_founder", issue)
    assert cli._main(["seal-founder-material"]) == 0
    assert calls==["preseal"]
    assert "EVA_PREVIEW_FOUNDER_MATERIAL_PRESEALED" in capsys.readouterr().out

    import io
    import sys
    from types import SimpleNamespace
    from research_formal_a_author import _POLICY
    expected=sha256(_POLICY).hexdigest().encode()
    stub=SimpleNamespace(buffer=io.BytesIO(expected+b"\n"))
    monkeypatch.setattr(sys,"stdin",stub)
    local={"pin":b"0"*64}
    def read(path,limit,*,private):
        assert path==cfg["state"]/capture.A_POLICY_PIN and limit==64 and private is True
        return local["pin"]
    monkeypatch.setattr(publish,"_read",read)
    monkeypatch.setattr("preview_refusal_detail.permission_detail",lambda *_:None)
    def verify(actual, *, lock_fd, verify_only):
        assert actual is cfg and os.fstat(lock_fd) and verify_only is True
        calls.append("verify")
    monkeypatch.setattr(publish,"publish_reviewed_founder",verify)
    assert cli._main(["verify-presealed-founder-material"])==2
    assert calls==["preseal"]
    local["pin"]=expected
    stub.buffer=io.BytesIO(expected+b"\n")
    assert cli._main(["verify-presealed-founder-material"])==0
    assert calls==["preseal","verify"]
    assert "EVA_PREVIEW_FOUNDER_EXISTING_PRESEAL_VERIFIED" in capsys.readouterr().out


def test_exact_fixed_paths_and_refuses_changed_trust_pin_before_issuance(tmp_path, monkeypatch):
    state=tmp_path/"state"
    trust=tmp_path/"trust"
    state.mkdir()
    trust.mkdir()
    cfg={"state":state,"trust":trust}
    monkeypatch.setattr(publish,"_root",lambda c,f:None)
    monkeypatch.setattr(publish,"_read",lambda path,limit,*,private:path.read_bytes())
    packet=b"review body"
    pin=state/capture.PRESEAL_REVIEW_PIN
    review=state/capture.PRESEAL_REVIEW
    pin.write_bytes(sha256(packet).hexdigest().encode())
    assert capture.armed(cfg)
    review.write_bytes(packet)
    def issue(c,*,lock_fd,read_preseal,independently_pinned_preseal_sha256):
        assert c is cfg and lock_fd==42
        assert sha256(read_preseal()).hexdigest()==independently_pinned_preseal_sha256
        pin.write_bytes(b"1"*64)
        read_preseal()
    monkeypatch.setattr(publish,"publish_founder",issue)
    with pytest.raises(PermissionError,match="preseal_review_pin_changed"):
        publish.publish_reviewed_founder(cfg,lock_fd=42)
    assert not (state/capture.PRESEAL).exists()


def test_bound_physical_material_cannot_be_replaced_or_have_extra_reservations(tmp_path, monkeypatch):
    from eva.kernel import canonical
    from eva.learning import preview_operator_host
    import prospective_comparison_host as comparison
    from research_formal_material import pinned_files

    priv=tmp_path/"private"
    priv.mkdir()
    a=priv/"trial"
    a.mkdir()
    db=a/"cohort.sqlite"
    db.write_bytes(b"opaque cohort bytes")
    db.chmod(0o400)
    state=tmp_path/"state"
    b=state/"v3-registration"/"preseal"/"research-blind"
    b.mkdir(parents=True)
    reservation="d"*64
    source=b/(reservation+".sources.json")
    capsule=b/(reservation+".json")
    source.write_bytes(b"opaque source")
    capsule.write_bytes(b"opaque capsule")
    monkeypatch.setattr(cli,"_trusted_path",lambda *a,**k:None)
    stable=lambda s:(s.st_dev,s.st_ino)
    monkeypatch.setattr(preview_operator_host,"_private_path",lambda p,**k:stable(p.lstat()))
    monkeypatch.setattr(comparison,"_root_id",stable)
    monkeypatch.setattr(comparison,"_file_stamp",lambda p,l:comparison._stamp(p.lstat()))
    import research_formal_material as material
    monkeypatch.setattr(material,"_file_bytes",lambda p,**k:p.read_bytes())
    cfg={"private":priv,"state":state,"evaluator_uid":1003}
    pin={"cohort_sha256":sha256(db.read_bytes()).hexdigest(),
         "blind_pool_sha256":sha256(canonical([[reservation,sha256(source.read_bytes()).hexdigest(),
                       sha256(capsule.read_bytes()).hexdigest()]]).encode()).hexdigest()}
    assert len(pinned_files(cfg,pin)[2])==1
    db.chmod(0o600)
    with pytest.raises(PermissionError,match="cohort_not_closed"):
        pinned_files(cfg,pin)
    db.chmod(0o400)
    capsule.write_bytes(b"replaced capsule")
    with pytest.raises(PermissionError,match="preseal_material_changed"):
        pinned_files(cfg,pin)
    capsule.write_bytes(b"opaque capsule")
    (b/(reservation+".spent")).touch()
    with pytest.raises(PermissionError,match="unsealed_inventory"):
        pinned_files(cfg,pin)
    (b/(reservation+".spent")).unlink()
    db.with_name("cohort.sqlite-wal").touch()
    with pytest.raises(PermissionError,match="cohort_not_closed"):
        pinned_files(cfg,pin)


@pytest.mark.parametrize("cut,visible", [("before_link", False), ("after_link", True), ("after_sync", True)])
def test_seal_marker_crash_never_exposes_torn_bytes(tmp_path, cut, visible):
    import stat
    import subprocess
    import sys

    code = """
import os, sys
import research_formal_signature_publish as issuer
from pathlib import Path
root,cut=sys.argv[1:]
issuer._file_bytes=lambda p,**k: Path(p).read_bytes()
real=issuer._link_complete_inode
def link(*args):
    if cut=='before_link': os._exit(97)
    real(*args)
    if cut=='after_link': os._exit(97)
issuer._link_complete_inode=link
fd=os.open(root,os.O_RDONLY|os.O_DIRECTORY)
def after():
    if cut=='after_sync': os._exit(97)
issuer._commit_marker(fd,'seal.json',b'signed test envelope',lambda:True,after=after)
"""
    proc=subprocess.run([sys.executable,"-c",code,str(tmp_path),cut],check=False)
    assert proc.returncode==97
    seal=tmp_path/"seal.json"
    assert seal.exists() is visible
    if visible:
        assert seal.read_bytes()==b"signed test envelope"
        assert stat.S_IMODE(seal.stat().st_mode)==0o600
    else:
        assert not list(tmp_path.iterdir())
