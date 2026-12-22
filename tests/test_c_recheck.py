"""Real retained A/B replay and subprocess protocol tests; no real C verdict."""
import json
import os
from pathlib import Path
import signal
import sys
import time

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "work/growth"))
import recheck_c
import run_growth
from observe import Snapshot, inventory
from protocol import atomic, file_sha, files, read

ARCHIVE = os.environ.get("EVA_C_PARENT_ARCHIVE")


@pytest.fixture(scope="module")
def parent_data(tmp_path_factory):
    if not ARCHIVE:
        pytest.skip("set EVA_C_PARENT_ARCHIVE to the pinned preserved archive")
    with recheck_c.preserved(Path(ARCHIVE)) as parent:
        manifest, paths, proof = recheck_c.parent_checkpoint(parent, tmp_path_factory.mktemp("real-ab-replay"))
        yield parent, manifest, paths, proof


def test_real_ab_replayed_and_c_kill_is_not_promoted(parent_data):
    parent, _, paths, proof = parent_data
    assert [p.name for p in paths] == ["A-001", "B-002"]
    assert proof["original_c_exit"] == -signal.SIGKILL
    assert proof["original_result"] == "BLOCKED"
    compare = proof["pair"]["comparison"]
    assert [compare[k]["attempts"] for k in ("with_a", "without_a")] == [1, 3]
    assert all(compare[k]["blind_exact"] for k in ("with_a", "without_a"))
    assert compare["blind_cases"] == compare["a_used_on_blind_cases"] == 16
    assert proof["b_request_count"] == 99
    assert read(parent / "result.json")["verdict"] == "BLOCKED"


def test_tampered_parent_tar_refused(tmp_path, parent_data):
    corrupt = tmp_path / "tampered.tar.gz"
    original = Path(ARCHIVE).read_bytes()
    corrupt.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
    with pytest.raises(run_growth.Blocked, match="archive_sha256"):
        with recheck_c.preserved(corrupt):
            pytest.fail("tampered archive opened")


WORKER = r"""
import json, os, signal, sys, time
control, inventory, mode = sys.argv[1:]
launch = json.load(open(control + "/launch.json"))
def frame(kind, **data):
    print(json.dumps(dict(type=kind, token=launch["token"], **data)), flush=True)
assert "skill_b" not in launch and "previous_uses" not in launch
frame("boot", phase="C", inventory=json.loads(inventory))
if mode == "sigkill":
    os.kill(os.getpid(), signal.SIGKILL)
if mode == "eof":
    sys.exit(0)
if mode == "inflight":
    frame("request", method="GET", path="/v1/models", body="")
    assert json.loads(sys.stdin.readline())["error"] == "FixtureCancelled"
if mode == "broken-pipe":
    os.close(0)
    frame("request", method="GET", path="/v1/models", body="")
while not os.path.isfile(control + "/stop"):
    time.sleep(.01)
if mode == "hang":
    time.sleep(60)
if mode == "after-deadline":
    frame("request", method="GET", path="/v1/models", body="")
    assert json.loads(sys.stdin.readline()) == {"error": "phase_stop_requested"}
time.sleep(.45)
frame("closed", reason="phase_deadline")
"""


@pytest.mark.parametrize("mode", ["normal", "broken-pipe", "sigkill", "eof", "hang", "missing", "tamper", "after-deadline", "inflight"])
def test_c_supervisor_and_offline_regrade(tmp_path, monkeypatch, parent_data, mode):
    parent, old, paths, proof = parent_data
    baseline = files(parent)
    monkeypatch.setattr(recheck_c, "ACTIVITY_SECONDS", 1)
    monkeypatch.setattr(run_growth, "SHUTDOWN_GRACE_SECONDS", 1 if mode == "hang" else 3)
    manifest, state = recheck_c.configure_output(tmp_path, parent, paths, old, proof)
    assert set(files(tmp_path / "profile")) == {"eva.sqlite"}
    assert list((tmp_path / "evidence").iterdir()) == [tmp_path / "evidence/blind.json"]
    assert file_sha(tmp_path / "profile/eva.sqlite") == file_sha(paths[-1] / "closed.sqlite")
    manifest["deadline_epoch"] = time.time() + 120
    manifest["protection"] = {"exit": 0, "isolated_net": "net:[123]"}  # Test fixture, not native.
    atomic(tmp_path / "manifest.json", manifest)
    state["manifest"] = file_sha(tmp_path / "manifest.json")
    atomic(tmp_path / "state.json", state)
    with Snapshot(tmp_path / "profile/eva.sqlite") as db:
        boot = inventory(db)
    if mode == "missing":
        del boot["skills"][proof["pair"]["b"]["skill"]]
    assert not (tmp_path / "evidence/C-003").exists()
    monkeypatch.setattr(run_growth, "windows_provider", lambda _: old["provider"])
    relayed = []
    def upstream(*a, **k):
        relayed.append((a[0], a[1]))
        if mode == "inflight":
            limit = time.monotonic() + 3
            while not k["stop"]():
                assert time.monotonic() < limit
                time.sleep(.01)
            return None, None, b"", "FixtureCancelled"
        return 200, "application/json", b"{}", None
    monkeypatch.setattr(run_growth, "upstream", upstream)
    monkeypatch.setattr(run_growth, "worker_command", lambda _d, _p, _i, control:
                        [sys.executable, "-B", "-c", WORKER, str(control), json.dumps(boot), mode])
    expect = {"sigkill": "without_clean_checkpoint", "eof": "without_clean_checkpoint",
              "hang": "grace_expired", "missing": "cold_start_inventory_changed"}.get(mode)
    out = tmp_path / "evidence/C-001"
    if expect:
        with pytest.raises(run_growth.Blocked, match=expect):
            run_growth.phase(tmp_path, manifest, state, tmp_path, "C", predecessors=paths)
        assert not (out / "seal.json").exists()
        with pytest.raises(run_growth.Blocked, match="c_did_not_close_cleanly"):
            recheck_c.regrade(tmp_path, paths, proof, old, tmp_path / "scratch")
    else:
        assert run_growth.phase(tmp_path, manifest, state, tmp_path, "C", predecessors=paths) == "phase_deadline"
        proc = read(out / "process.json")
        assert proc["exit"] == 0 and proc["closed"]["reason"] == "phase_deadline"
        assert proc["closed_elapsed_s"] >= 1.4
        if mode == "after-deadline":
            assert not relayed
        if mode == "inflight":
            assert relayed == [("GET", "/v1/models")]
            assert read(out / "wire.jsonl")["error"] == "FixtureCancelled"
        assert proc["relay_disconnected"] == (mode == "broken-pipe")
        if mode == "tamper":
            (out / "closed.sqlite").write_bytes(b"modified")
            with pytest.raises(run_growth.Blocked, match="c_seal_mismatch"):
                recheck_c.regrade(tmp_path, paths, proof, old, tmp_path / "scratch")
        else:
            status, reason, _ = recheck_c.regrade(tmp_path, paths, proof, old, tmp_path / "scratch")
            assert (status, reason) == ("FAIL", "no_verified_c_application_depends_on_b")
    assert files(parent) == baseline
