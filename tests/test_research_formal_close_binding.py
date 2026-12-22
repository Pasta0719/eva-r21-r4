"""Check the new close-to-issue binding without running a trial or signing."""
import pytest

from eva.kernel import canonical, digest
import research_founder_capture as capture


def test_approved_dossier_must_use_same_capture_interval(tmp_path,monkeypatch):
    cfg={"state":tmp_path}
    birth={"owner":"disposable","transfer_sha256":digest("transfer")}
    seal=digest("prior seal")
    lease=digest("stop lease")
    start={"format":"eva-preview-v3-founder-capture-start/1",
           "birth_sha256":digest({"owner":"disposable"}),"baseline_sha256":digest("initial"),
           "preseal_sha256":seal,"started_at":10}
    relay={"count":2,"relay_sha256":digest("requests"),"terminal":"founder_evidence_ready"}
    closed={"format":"eva-preview-v3-founder-capture-closed/1","start_sha256":digest(start),
            "birth_transfer_sha256":digest(birth),"closed_at":20,"relay":relay,
            "visible_sources_sha256":digest("mounted public inputs")}
    reviewed={"format":"eva-preview-v3-founder-wire-review/1","start_sha256":digest(start),
              "birth_transfer_sha256":digest(birth),"lease_sha256":lease,
              "relay_sha256":relay["relay_sha256"],"visible_sources_sha256":closed["visible_sources_sha256"]}
    for name,value in ((capture.PRESEAL,{}),(capture.START,start),
                       (capture.CLOSED,closed),(capture.WIRE_REVIEW,reviewed)):
        (tmp_path/name).write_bytes(canonical(value).encode())
    monkeypatch.setattr(capture,"_read",lambda path:path.read_bytes())
    monkeypatch.setattr(capture,"checked_preseal",lambda *a,**kw:(seal,40))
    monkeypatch.setattr(capture,"time",lambda:30)
    review={"preseal_sha256":seal,"visible_sources_sha256":closed["visible_sources_sha256"],
            "model_input_history_sha256":relay["relay_sha256"],"lease_sha256":lease,
            "capture_started_at":10,"capture_ended_at":20}
    capture.match_review(cfg,review,birth,b"public",closed_dossier=True)
    for key,value in (("capture_started_at",9),("capture_ended_at",21)):
        with pytest.raises(PermissionError,match="capture_review_mismatch"):
            capture.match_review(cfg,{**review,key:value},birth,b"public",closed_dossier=True)


def test_closed_issuer_reads_only_independently_pinned_fixed_protected_handoff(tmp_path,monkeypatch):
    from hashlib import sha256
    import research_formal_signature_publish as publish
    import wsl_preview as cli

    cfg={"state":tmp_path}
    root=tmp_path/publish._CLOSED_INTAKE
    root.mkdir(mode=0o700,parents=True)
    monkeypatch.setattr(cli,"_trusted_path",lambda *a,**k:None)
    monkeypatch.setattr(publish,"_root",lambda c,fd:None)
    monkeypatch.setattr(publish,"_read",lambda p,*a,**k:p.read_bytes())
    for name in ("closed-review","placement"):
        raw=name.encode()
        (root/(name+".json")).write_bytes(raw)
        (root/(name+".sha256")).write_bytes(sha256(raw).hexdigest().encode())

    def issue(c,w,**k):
        assert c==cfg and k["lock_fd"]==42
        assert publish._proof_bytes(k["read_placement"],k["independently_pinned_placement_sha256"],20)==b"placement"
        assert publish._proof_bytes(k["read_closed_review"],k["independently_pinned_closed_review_sha256"],20)==b"closed-review"

    monkeypatch.setattr(publish,"publish_placement",issue)
    publish.publish_reviewed_placement(cfg,object(),lock_fd=42)
    (root/"placement.json").write_bytes(b"substituted")
    with pytest.raises(PermissionError,match="signing_review_changed"):
        publish.publish_reviewed_placement(cfg,object(),lock_fd=42)
    (root/"extra").touch()
    with pytest.raises(PermissionError,match="inventory_changed"):
        publish.publish_reviewed_placement(cfg,object(),lock_fd=42)
