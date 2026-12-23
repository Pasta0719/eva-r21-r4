"""Supply must not seal forever on exposure recording state.

Real machine 2026-12-24: five authorized requests sat supply-waiting,
drafts empty, exposure incomplete.  Recording only ever started on a
fresh profile, and one capture gap latched incomplete forever, so an
existing profile could never reach draft generation again.
"""
import asyncio
import json

import httpx

from eva.cognition import daily_wire_exposure as exposure


def _post(wire, payload):
    asyncio.run(wire.before_request(
        httpx.Request("POST", "http://local", json=payload)))


def test_existing_profile_starts_epoch_and_snapshots(tmp_path):
    path = tmp_path / "wire.db"
    wire = exposure.WireExposure(path, "id")  # not fresh: existing profile
    assert wire.snapshot([], set()) is None
    assert wire.status_reason() == "wire_no_calls_in_epoch"
    _post(wire, {"messages": [{"content": "hello-1"}]})
    snap = wire.snapshot([], set())
    assert snap["epoch"] == 1
    assert snap["epoch_reason"] == "pre_epoch_unrecorded"
    assert snap["calls"] == 1
    assert wire.rejects(["hello-1"])
    wire.close()


def test_capture_gap_rolls_epoch_instead_of_sealing(tmp_path):
    path = tmp_path / "wire.db"
    wire = exposure.WireExposure(path, "id", fresh=True)
    _post(wire, {"input": "before-gap"})
    asyncio.run(wire.before_request(httpx.Request(
        "POST", "http://local", content=b"not-json")))
    assert wire.snapshot([], set()) is None
    assert wire.status_reason().startswith("wire_capture_gap:")
    _post(wire, {"input": "after-gap"})
    snap = wire.snapshot([], set())
    assert snap["epoch"] == 2
    assert snap["epoch_reason"] == "after_capture_gap"
    assert snap["gap_reason"]
    # Tokens from before the gap stay in the inventory (stricter check).
    assert wire.rejects(["before-gap"]) and wire.rejects(["after-gap"])
    wire.close()
    resumed = exposure.WireExposure(path, "id")
    assert resumed.snapshot([], set())["epoch"] == 2
    resumed.close()


def test_identity_mismatch_reason_is_specific(tmp_path):
    path = tmp_path / "wire.db"
    wire = exposure.WireExposure(path, "id", fresh=True)
    wire.close()
    other = exposure.WireExposure(path, "another")
    assert other.snapshot([], set()) is None
    assert other.status_reason() == "wire_identity_mismatch"


def test_generated_draft_reports_specific_exposure_reason(tmp_path):
    from daily_evaluation_supply import generated_draft
    exposure_path = tmp_path / "evaluation-exposure.json"
    exposure_path.write_text(json.dumps(
        {"status": "incomplete", "reason": "wire_no_calls_in_epoch"}),
        encoding="utf8")
    row = {"id": "a" * 64, "identity": "id", "sources": ["b" * 64],
           "task": {"criterion": "資料ごとに4条件を埋め、一致条件と分岐点を列挙できること",
                    "operation": "各資料から対象者・評価尺度・薬の種類と用量・継続期間を抽出し、条件を対比表にまとめる",
                    "input_type": "texts",
                    "output_type": "texts", "dataset": "d"}}
    policy = {"scope": "standing-domain/1",
              "research_authoring": {"grammar": "research/1", "version": 1}}
    reason = generated_draft(row, [(policy, tmp_path)], exposure_path,
                             tmp_path / "drafts")
    assert reason == "evaluation_wire_unavailable:wire_no_calls_in_epoch"
