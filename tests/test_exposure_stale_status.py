"""Exposure status must describe the present, not a recovered past.

Real machine 2026-12-24: the screen showed
「評価資料の受領が止まっています（evaluation_exposure_incomplete）」
after supply had already recovered and a skill was adopted.  That was
the legacy ingress record written before exposure got its own key;
nothing ever cleared it, and the current exposure state was not shown
at all.
"""
import asyncio
import json
from types import SimpleNamespace

import httpx

from eva.cognition import daily_wire_exposure as exposure
from eva.daily import Daily, evaluation_status_messages


def test_legacy_exposure_record_is_not_shown():
    assert evaluation_status_messages({
        "ingress": {"status": "unavailable",
                    "reason": "evaluation_exposure_incomplete"},
        "exposure": {"status": "available", "reason": None,
                     "pending": 0}}) == []
    assert evaluation_status_messages({}) == []
    assert evaluation_status_messages(None) == []


def test_current_exposure_problem_is_plain_and_scoped():
    messages = evaluation_status_messages({
        "exposure": {
            "status": "unavailable", "pending": 2,
            "reason": "evaluation_exposure_incomplete:"
                      "wire_no_calls_in_epoch"}})
    assert len(messages) == 1
    assert "2件の依頼待ち" in messages[0]
    assert "自動で回復します" in messages[0]
    assert "会話と既にある資料での学習は進みます" in messages[0]


def test_material_inbox_clears_stale_ingress_and_writes_exposure(
        tmp_path, monkeypatch):
    daily = Daily.__new__(Daily)
    daily.directory = tmp_path
    daily.public = tmp_path / "public"
    daily.public.mkdir()
    daily.wire = None
    daily.protected_training = None
    daily.loop_errors = {}
    daily.request_cursor = ""
    records = {
        "daily-evaluation-ingress": {
            "status": "unavailable",
            "reason": "evaluation_exposure_incomplete"},
        "daily-evaluation-exposure": {
            "status": "unavailable",
            "reason": "evaluation_exposure_incomplete:wire_unavailable"},
    }
    store = SimpleNamespace(
        get=lambda table, key, default=None: records.get(key, default),
        put=lambda table, key, value: records.__setitem__(key, value))
    app = SimpleNamespace(store=store, closed=False)

    async def fake_poll(*args):
        app.closed = True

    daily.inbox = SimpleNamespace(poll=fake_poll)
    import eva.cognition.independent_material as material
    monkeypatch.setattr(material, "rejudge_held", lambda store: None)
    monkeypatch.setattr(material, "hold_expired", lambda app: None)
    monkeypatch.setattr(material, "refresh", lambda app: None)
    monkeypatch.setattr(material, "request_page",
                        lambda store, kind, cursor: ([], ""))
    asyncio.run(daily.material_inbox(app))
    assert records["daily-evaluation-ingress"]["status"] == "available"
    assert records["daily-evaluation-exposure"]["status"] == "available"
    published = json.loads(
        (tmp_path / "evaluation-exposure.json").read_text())
    assert published["reason"] == "no_pending_requests"


def test_inbox_poll_clears_rejection_once_no_file_fails(
        tmp_path, monkeypatch):
    from eva.cognition import independent_material as material

    records = {"daily-evaluation-ingress": {
        "status": "rejected_or_unavailable",
        "reason": "evaluation_expired", "file": "gone.evidence.json"}}
    store = SimpleNamespace(
        get=lambda table, key, default=None: records.get(key, default),
        put=lambda table, key, value: records.__setitem__(key, value))
    app = SimpleNamespace(store=store)
    inbox = material.Inbox(tmp_path, "ab" * 32)
    monkeypatch.setattr(
        material.file_access, "policy",
        lambda store: SimpleNamespace(
            local=lambda directory, scope: directory))
    monkeypatch.setattr(material.file_access, "directory",
                        lambda root: None)
    asyncio.run(inbox.poll(app, tmp_path / "staging"))
    assert records["daily-evaluation-ingress"]["status"] == "available"


def test_text_mentioning_image_fields_is_captured(tmp_path):
    wire = exposure.WireExposure(tmp_path / "wire.db", "id", fresh=True)
    asyncio.run(wire.before_request(httpx.Request(
        "POST", "http://local",
        json={"messages": [{"content":
                            'image_url と data:image/ の話'}]})))
    assert wire.snapshot([], set()) is not None
    assert wire.status_reason() is None
    wire.close()


def test_actual_image_part_still_closes_epoch(tmp_path):
    wire = exposure.WireExposure(tmp_path / "wire.db", "id", fresh=True)
    asyncio.run(wire.before_request(httpx.Request(
        "POST", "http://local",
        json={"messages": [{"content": [
            {"type": "image_url",
             "image_url": {"url": "data:image/png;base64,xx"}}]}]})))
    assert wire.snapshot([], set()) is None
    assert wire.status_reason().startswith("wire_capture_gap:")
    wire.close()


def test_token_limit_rolls_epoch_in_same_request(tmp_path, monkeypatch):
    monkeypatch.setattr(exposure, "MAX_TOKENS", 4)
    wire = exposure.WireExposure(tmp_path / "wire.db", "id", fresh=True)

    def post(text):
        asyncio.run(wire.before_request(httpx.Request(
            "POST", "http://local", json={"input": text})))

    post("alpha-1 beta-2")
    assert wire.snapshot([], set())["epoch"] == 1
    # The inventory is full; this request itself fits, so it becomes
    # the first captured call of the next epoch instead of a gap that
    # waits for a later request.
    post("gamma-3 delta-4")
    snap = wire.snapshot([], set())
    assert snap["epoch"] == 2
    assert snap["calls"] == 1
    assert snap["gap_reason"] == "wire_capture_token_limit"
    assert wire.rejects(["gamma-3"])
    wire.close()
