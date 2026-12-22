"""Isolated local test; UID-zero ownership attestation simulated, no WSL."""
from copy import deepcopy
import os
from pathlib import Path
import stat
from types import SimpleNamespace

import pytest

import deployment_material
from eva.kernel import canonical, digest, uid
from eva.learning.protected_outcome_inspection import EvaluatorScope
from later_blind_channel import BlindTicket
import prospective_comparison_host as host
from prospective_scope_index import DOMAIN
from test_research_matched_task import case


def checked_stamp(info, limit=524288):
    # Simulate activated root ownership without loosening production checks.
    assert stat.S_ISREG(info.st_mode) and stat.S_IMODE(info.st_mode)==0o600
    assert info.st_nlink==1 and 1<=info.st_size<=limit
    return host._stamp(info)


@pytest.fixture
def installed(tmp_path, monkeypatch):
    native_uid=os.getuid()
    vault=tmp_path/"research-blind"
    vault.mkdir(mode=0o700)
    descriptor,header,leaf=case()
    owner,plan=uid(),digest("fixed A plan")
    header.update(owner=owner,plan=plan)
    index={"format":DOMAIN,"owner":owner,"plan":plan,"components":[],"entries":[vars(leaf)]}
    scope=EvaluatorScope(owner,digest("parent"),0,None,uid(),digest("study"),digest("precommit"),
                         digest("policy"),plan,digest(index),digest("source manifest"))
    source=vault/(leaf.reservation+".sources.json")
    source.write_bytes(canonical(descriptor).encode())
    source.chmod(0o600)
    capsule=vault/(leaf.reservation+".json")
    capsule.write_bytes(b"opaque and unopened, even if not valid JSON")
    capsule.chmod(0o600)

    from types import ModuleType
    fake_os=ModuleType("simulated_native_root")
    fake_os.__dict__.update(os.__dict__)
    fake_os.getuid=fake_os.geteuid=lambda:0
    monkeypatch.setattr(host,"os",fake_os)
    def root_id(info):
        assert stat.S_ISDIR(info.st_mode) and stat.S_IMODE(info.st_mode)==0o700
        assert info.st_uid==native_uid
        return info.st_dev,info.st_ino
    monkeypatch.setattr(host,"_root_id",root_id)
    monkeypatch.setattr(host,"_file_stamp",lambda path,limit:checked_stamp(path.lstat(),limit))
    monkeypatch.setattr("wsl_preview._trusted_path",lambda value,**kwargs: root_id(value.lstat()))
    def verified_read(path, **options):
        assert path==source  # No corpus opening even on valid configuration.
        return deployment_material._file_bytes(path,**{**options,"uid":native_uid})
    monkeypatch.setattr(host,"_file_bytes",verified_read)
    ticket=BlindTicket(digest("nonce"),digest("request"),leaf.task_scope,leaf.blind)
    return SimpleNamespace(vault=vault,descriptor=descriptor,scope=scope,header=header,
        index=index,source=source,leaf=leaf,capsule=capsule,ticket=ticket)


def configure(m):
    return host.configure(m.vault,canonical(m.index).encode(),scope=m.scope,header=m.header)


def test_actual_root_helper_reconstructs_committed_b_and_reserves_before_measuring(installed):
    m=installed
    item=configure(m)
    assert item.task.key==m.header["task"] and item.replay==[9,10]
    assert item.current()
    with pytest.raises(PermissionError,match="unbound_reservation"):
        item.reserve(BlindTicket(m.ticket.nonce,m.ticket.request_sha256,digest("wrong B"),m.ticket.commitment),live=lambda:True)
    item.reserve(m.ticket,live=lambda:True)
    assert item.current()
    assert (m.vault/(m.leaf.reservation+".comparison-spent")).is_file()
    with pytest.raises(PermissionError,match="already_spent"):
        configure(m)
    with pytest.raises(PermissionError,match="already_spent"):
        item.reserve(m.ticket,live=lambda:True)
    assert not (m.vault/(m.leaf.reservation+".spent")).exists()


def test_source_or_opaque_capsule_replacement_denies_before_spend(installed):
    m=installed
    item=configure(m)
    m.capsule.write_bytes(b"different bytes")
    assert not item.current()
    with pytest.raises(PermissionError,match="unbound_reservation"):
        item.reserve(m.ticket,live=lambda:True)
    wrong=deepcopy(m.descriptor)
    wrong["files"][0]["document_id"]=uid()
    m.source.write_bytes(canonical(wrong).encode())
    with pytest.raises(PermissionError,match="observed_scope_changed"):
        configure(m)
    assert not (m.vault/(m.leaf.reservation+".comparison-spent")).exists()


def test_v3_declines_uncommitted_or_nondelegated_index_and_recovered_partial_spend(installed):
    m=installed
    actual_index=deepcopy(m.index)
    m.index["entries"][0]["blind"]=digest("uncommitted")
    with pytest.raises(PermissionError,match="not_committed"):
        configure(m)
    m.index=actual_index
    old=m.header["scope"]
    m.header["scope"]=digest("new task chosen; not in scope")
    with pytest.raises(PermissionError,match="unknown_task"):
        configure(m)
    m.header["scope"]=old
    (m.vault/(m.leaf.reservation+".spent")).touch()
    with pytest.raises(PermissionError,match="already_spent"):
        configure(m)


def test_root_dispatch_never_routes_v3_to_fixed_scope_or_opens_proof_with_stale_lock(installed,monkeypatch):
    import first_alternate_sequence
    import later_precheck
    import machine_later_verification
    import matched_later_dispatch
    from eva.learning import preview_retained_snapshot
    m=installed
    monkeypatch.setattr(matched_later_dispatch,"os",host.os)
    monkeypatch.setattr("wsl_preview._idle",lambda *ids:True)
    monkeypatch.setattr("wsl_preview._role_uids",lambda cfg:(1200,1201,1202))
    monkeypatch.setattr(machine_later_verification,"verify_machine_later",lambda *a,**k:pytest.fail("legacy fallback"))
    monkeypatch.setattr(preview_retained_snapshot,"_load_supervised_retained_file",lambda *a,**k:pytest.fail("proof should not open"))
    monkeypatch.setattr(later_precheck,"_read_trial_spec",lambda cfg:{"format":"test-v3-shape-only"})
    monkeypatch.setattr(deployment_material,"_trial_format",lambda spec:3)
    cfg={"cold_uid":1201,"evaluator_uid":1200,"evaluator_gid":1200,"state":m.vault.parent}
    opts=dict(cold_fd=5,pin=None,proof_fd=6,proof_sha=digest("unused proof"))
    with pytest.raises(PermissionError, match="missing_prospective_config"):
        matched_later_dispatch.run_matched_after_cold(cfg,None,**opts)
    def no_lock(cfg, fd):
        raise PermissionError("stale lock")
    monkeypatch.setattr(first_alternate_sequence,"_require_existing_lock",no_lock)
    with pytest.raises(PermissionError, match="stale lock"):
        matched_later_dispatch.run_matched_after_cold(cfg,None,research=(b"{}",lambda:True),lock_fd=7,**opts)


@pytest.mark.parametrize("status", [
    ("evidence_wait", None),
    ("time_limit", None),
    ("matched_comparison_validated_acquisition_advantage", object()),
    "matched_acquisition_stopped",
])
def test_legacy_exit_cannot_confirm_new_incomplete_research(status, capsys):
    from wsl_preview import _report_trial_disposition

    with pytest.raises(PermissionError, match="preview_unknown_trial_disposition"):
        _report_trial_disposition(status)
    assert not capsys.readouterr().out
