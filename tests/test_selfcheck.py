"""Startup self-check: the four real-machine questions, asked by EVA
itself through the public-lookup route, recorded in selfcheck.json.

The owner must not have to ask four questions and paste the answers
back before a fresh build is known to work on the real machine.
"""
import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

from eva import selfcheck

ROOT = Path(__file__).resolve().parents[1]

GOOD = {
    "fx": ("1ドルは161.76円です（2026年12月23日公表の基準レート）",
           "public_lookup_fx_rate"),
    "weather": ("明日の練馬区は晴れで、最高気温は12度です。",
                "public_lookup_jma"),
    "news": ("野球の見出しです。「巨人が勝ちました」（NHK）",
             "public_lookup_news_feed"),
    "library": ("練馬区の図書館のこととして調べました。開館時間は"
                "平日9:00から20:00です。", "public_lookup_web"),
}


def fake_app(tmp_path, *, web_enabled=True):
    daily = SimpleNamespace(
        directory=tmp_path, instance="test-instance",
        web_frontend="https://example.invalid",
        protected_training=None, selfcheck_state=None)
    store = SimpleNamespace(
        get=lambda section, key, default=None:
            {"enabled": web_enabled} if (section, key) == ("permissions", "web")
            else default)
    return SimpleNamespace(
        daily=daily, store=store, closed=False, chat_pending=set(),
        settings={"background_enabled": True})


def run(app, answers):
    calls = []
    sleeps = []

    async def respond(app_, bundle, turn, trace):
        calls.append((bundle.query, turn))
        for check in selfcheck.CHECKS:
            if bundle.query == check["question"]:
                bundle.provenance["dialogue_web_sources"] = [
                    {"title": "出典", "url": "https://example.invalid/x"}]
                return answers[check["id"]]
        raise AssertionError(bundle.query)

    async def sleep(seconds):
        sleeps.append(seconds)

    record = asyncio.run(selfcheck.run_checks(
        app, respond_fn=respond, pacing_seconds=13.0, sleep=sleep))
    return record, calls, sleeps


def test_four_checks_pass_and_record_is_written(tmp_path):
    app = fake_app(tmp_path)
    record, calls, sleeps = run(app, GOOD)
    assert record["overall"] == "pass"
    assert [c["id"] for c in record["checks"]] == [
        "fx", "weather", "news", "library"]
    assert all(c["ok"] for c in record["checks"])
    # Asked through the lookup route with a self-check turn id, never
    # as a conversation turn the owner did not make.
    assert all(turn.startswith("selfcheck:") for _, turn in calls)
    # Pacing between checks respects the search interval.
    assert sleeps == [13.0, 13.0, 13.0]
    saved = json.loads((tmp_path / "selfcheck.json").read_text("utf-8"))
    assert saved["overall"] == "pass"
    assert saved["checks"][3]["sources"][0]["url"].endswith("/x")
    assert app.daily.selfcheck_state["overall"] == "pass"


def test_failure_is_recorded_with_reason_not_raised(tmp_path):
    answers = dict(GOOD)
    answers["library"] = (
        "練馬区の図書館のこととして調べました。調べましたが、資料に"
        "答えの根拠が見つかりませんでした。",
        "public_lookup_sources")
    answers["fx"] = ("公開情報を確認できませんでした。",
                     "public_lookup_unavailable")
    record, _, _ = run(fake_app(tmp_path), answers)
    assert record["overall"] == "fail"
    by_id = {c["id"]: c for c in record["checks"]}
    assert by_id["weather"]["ok"] and by_id["news"]["ok"]
    assert not by_id["library"]["ok"] and by_id["library"]["reason"]
    assert not by_id["fx"]["ok"] and by_id["fx"]["reason"]


def test_clarification_and_empty_answers_fail():
    assert not selfcheck.judge(
        "library", "どこの図書館ですか？地域名を教えてください。",
        "public_lookup_clarification")[0]
    assert not selfcheck.judge("weather", "", "no_route")[0]
    # An answer about the wrong thing is not a pass.
    assert not selfcheck.judge(
        "news", "今日の見出しです。", "public_lookup_news_feed")[0]


def test_exception_in_one_check_does_not_stop_the_rest(tmp_path):
    answers = dict(GOOD)

    async def respond(app_, bundle, turn, trace):
        if "天気" in bundle.query:
            raise RuntimeError("jma down")
        for check in selfcheck.CHECKS:
            if bundle.query == check["question"]:
                return answers[check["id"]]

    async def sleep(seconds):
        pass

    record = asyncio.run(selfcheck.run_checks(
        fake_app(tmp_path), respond_fn=respond,
        pacing_seconds=0, sleep=sleep))
    assert record["overall"] == "fail"
    by_id = {c["id"]: c for c in record["checks"]}
    assert len(record["checks"]) == 4
    assert "jma down" in by_id["weather"]["reason"]


def test_disabled_configuration_records_skipped(tmp_path, monkeypatch):
    monkeypatch.delenv("EVA_SELFCHECK", raising=False)
    app = fake_app(tmp_path, web_enabled=False)

    async def sleep(seconds):
        raise AssertionError("skipped check must not wait")

    record = asyncio.run(selfcheck.run_once(app, sleep=sleep))
    assert record["overall"] == "skipped"
    saved = json.loads((tmp_path / "selfcheck.json").read_text("utf-8"))
    assert saved["overall"] == "skipped" and saved["reason"]


def test_start_eva_updates_itself_safely():
    script = (ROOT / "Start-EVA.ps1").read_text(encoding="utf-8")
    # Fast-forward only, never a merge that can conflict or destroy.
    assert "pull --ff-only" in script
    assert "merge-base --is-ancestor" in script
    # Local changes and a non-main branch are left untouched.
    assert "status --porcelain" in script
    assert '$branch -ne "main"' in script
    # Opt-out and the restart-once guard exist, and the outcome is
    # recorded where it can be read afterwards.
    assert "-NoUpdate" in script and "EVA_NO_UPDATE" in script
    assert "EVA_SELF_UPDATED" in script
    assert "startup-update.json" in script
    # ASCII only (Windows PowerShell 5.1 mojibake rule, PR #66).
    script.encode("ascii")
