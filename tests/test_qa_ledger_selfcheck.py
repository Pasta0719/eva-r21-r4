"""QA repair 2026-12-28: ledger snapshot, stagnation digestion,
self-check acquisition/wrong-answer split, FX freshness/current,
protected input exceeding the context.

Known-answer synthetic tests.  Each names the real-machine shape it
replaces; none of them touches the library-search route.
"""
import asyncio
import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

from eva import selfcheck
from eva.cognition import session_sweep
from eva.memory import Store
from eva.research import fx_rate
from eva.work_ledger import audit, self_test

NOW = datetime(2026, 12, 28, 5, 0,
               tzinfo=timezone(timedelta(hours=9)))


def stamp(hours_ago):
    return (NOW.astimezone(timezone.utc)
            - timedelta(hours=hours_ago)).isoformat()


def session_row(ident, state, reason, hours_ago, journal=None, **extra):
    return {"id": ident, "kind": "cognition_session", "state": state,
            "reason": reason, "stage": "reason", "reason_calls": 12,
            "action_calls": 8, "failures": 3, "pending": None,
            "inference_inflight": None, "refs": [],
            "seed": {"table": "research_followup", "record": ident,
                     "content": ident, "label": ident},
            "journal": journal if journal is not None else [
                {"kind": "technical_failure", "at": stamp(hours_ago)}],
            "at": stamp(hours_ago), **extra}


def make_app(tmp_path, rows):
    store = Store(tmp_path / "eva.db")
    for row in rows:
        store.put("operational", row["id"], row)
    return SimpleNamespace(store=store), store


# -- ledger: audit during writing ------------------------------------

def test_ledger_self_test_includes_concurrent_writing_case():
    result = self_test()
    assert result["ok"], result["failures"]
    assert result["cases"] >= 28


def test_audit_reports_snapshot(tmp_path):
    app, store = make_app(tmp_path, [
        session_row("s1", "paused", "session_budget_used", 1)])
    result = audit(tmp_path / "eva.db", now=NOW)
    assert result["snapshot"] is True
    assert result["hash_mismatch_count"] == 0
    store.close()


# -- stagnation digestion ---------------------------------------------

def test_failure_journal_is_not_progress():
    row = session_row("s", "paused", "session_budget_used", 30, journal=[
        {"kind": "technical_failure", "at": stamp(30)},
        {"kind": "no_progress", "at": stamp(29)},
        {"kind": "format_failure", "at": stamp(28)},
        {"kind": "resumed", "at": stamp(27)},
    ])
    assert session_sweep.progress_mark(row) == 0
    row["journal"].append({"kind": "validated_plan", "at": stamp(26)})
    row["completed_intents"] = ["a"]
    assert session_sweep.progress_mark(row) == 2


def test_repeated_failure_resumes_expire_instead_of_cycling(tmp_path):
    # Resumed 3 times, produced only failures since: the attempt
    # count must not reset, and the session expires with a reason.
    row = session_row(
        "stuck", "paused", "session_budget_used", 30,
        journal=[{"kind": "technical_failure", "at": stamp(30)},
                 {"kind": "no_progress", "at": stamp(29)}],
        sweep={"attempts": 3, "progress_mark": 0,
               "revision": session_sweep.SWEEP_REVISION})
    app, store = make_app(tmp_path, [row])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["expired"] == 1
    closed = store.get("operational", "stuck")
    assert closed["state"] == "expired"
    assert closed["reason"] == \
        "resume_attempts_exhausted_without_progress"
    store.close()


def test_deferred_backlog_is_counted_with_oldest_age(tmp_path):
    rows = [session_row(f"r{i}", "ready", None, 1) for i in range(20)]
    rows.append(session_row("old", "paused", "session_budget_used", 90))
    app, store = make_app(tmp_path, rows)
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["resumed"] == 0
    assert counts["resume_deferred_ready_queue"] == 1
    assert counts["backlog_deferred"] == 1
    assert counts["oldest_deferred_hours"] == 90.0
    store.close()


def test_backlog_deferred_blocks_new_admission_only_while_fresh():
    from eva.cognition import session
    fresh = SimpleNamespace(_session_sweep_counts={
        "backlog_deferred": 260,
        "at": datetime.now(timezone.utc).isoformat()})
    assert session._backlog_deferred(fresh) == 260
    stale = SimpleNamespace(_session_sweep_counts={
        "backlog_deferred": 260, "at": stamp(2)})
    assert session._backlog_deferred(stale) == 0
    assert session._backlog_deferred(SimpleNamespace()) == 0
    assert session._backlog_deferred(SimpleNamespace(
        _session_sweep_counts={"backlog_deferred": 0,
                               "at": stamp(0)})) == 0


# -- protected input exceeding the context ----------------------------

def _protected_journal():
    return [{"kind": "technical_failure", "status": "prompt_budget_exceeded",
             "at": stamp(30),
             "diagnostics": [{"error": "PromptBudgetExceeded",
                              "failure_stage": "before_http_context_fit",
                              "fit_reasons": [
                                  "protected_input_and_generation_floor_exceed_context",
                                  "protected_input_alone_exceeds_context"]}]}]


def test_protected_input_expires_after_one_repeated_refusal(tmp_path):
    row = session_row(
        "big", "paused", "prompt_budget_exceeded", 30,
        journal=_protected_journal(),
        sweep={"attempts": 1, "progress_mark": 0,
               "revision": session_sweep.SWEEP_REVISION})
    app, store = make_app(tmp_path, [row])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["expired"] == 1
    assert store.get("operational", "big")["reason"] == \
        "protected_input_exceeds_context"
    store.close()


def test_protected_input_first_refusal_still_resumes(tmp_path):
    row = session_row("big", "paused", "prompt_budget_exceeded", 30,
                      journal=_protected_journal())
    app, store = make_app(tmp_path, [row])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["resumed"] == 1 and counts["expired"] == 0
    store.close()


def test_floor_only_refusal_keeps_ordinary_resume(tmp_path):
    journal = _protected_journal()
    journal[0]["diagnostics"][0]["fit_reasons"] = [
        "protected_input_and_generation_floor_exceed_context"]
    row = session_row(
        "big", "paused", "prompt_budget_exceeded", 30, journal=journal,
        sweep={"attempts": 1, "progress_mark": 0,
               "revision": session_sweep.SWEEP_REVISION})
    app, store = make_app(tmp_path, [row])
    counts = session_sweep.sweep_sessions(app, moment=NOW)
    assert counts["resumed"] == 1 and counts["expired"] == 0
    store.close()


# -- self-check: acquisition failure vs wrong answer ------------------

def _news_source(title, *, hours_ago=1, kind="headline_feed",
                 context="プロ野球の巨人が勝ちました"):
    published = NOW - timedelta(hours=hours_ago)
    return {"title": title, "url": "https://example.invalid/x",
            "kind": kind, "source_name": "NHK", "publisher": "NHK",
            "published_at": published.isoformat(),
            "verified_quotes": [title],
            "context_excerpt": context, "excerpt": context,
            "body_excerpt": context}


def test_news_no_sources_is_acquisition_failure():
    result = selfcheck.assess(
        "news", "公開情報を確認できませんでした。",
        "public_lookup_unavailable", [], now=NOW)
    assert not result["ok"]
    assert result["failure_class"] == "acquisition_failure"
    assert result["answer_judgement"]["label"] == "取得失敗"
    assert result["reason"].startswith("取得失敗")


def test_news_off_topic_material_is_acquisition_failure():
    result = selfcheck.assess(
        "news", "いまの見出しです。「レスリング日本代表が金メダル」。",
        "public_lookup_news_feed",
        [_news_source("レスリング日本代表が金メダル",
                      context="レスリングの世界選手権で優勝した")],
        now=NOW)
    assert not result["ok"]
    assert result["failure_class"] == "acquisition_failure"


def test_news_usable_material_wrong_answer_is_wrong_answer():
    # Fresh on-topic material obtained, but the answer presents
    # headlines that are not the obtained ones.
    result = selfcheck.assess(
        "news", "いまの見出しです。「阪神が大勝しました」。",
        "public_lookup_news_feed",
        [_news_source("巨人が勝ちました")], now=NOW)
    assert not result["ok"]
    assert result["failure_class"] == "wrong_answer"
    assert result["reason"].startswith("誤答")


def test_news_pass_has_no_failure_class():
    result = selfcheck.assess(
        "news", "いまの見出しです。「巨人が勝ちました」。",
        "public_lookup_news_feed",
        [_news_source("巨人が勝ちました")], now=NOW)
    assert result["ok"] and result["failure_class"] == "none"


# -- self-check FX: freshness and current value -----------------------

def test_fx_stale_reference_rate_fails_as_acquisition():
    result = selfcheck.assess(
        "fx", "1ドルは161.95円です（2026年12月20日公表の基準レート）。",
        "public_lookup_fx_rate", now=NOW)
    assert not result["ok"]
    assert result["failure_class"] == "acquisition_failure"
    assert result["fx_split"]["reference"] == "stale"
    assert result["fx_split"]["age_days"] == 8


def test_fx_missing_publication_date_cannot_prove_freshness():
    result = selfcheck.assess(
        "fx", "1ドルは161.95円です。", "public_lookup_fx_rate", now=NOW)
    assert not result["ok"]
    assert result["fx_split"]["reference"] == "unconfirmed"


def test_fx_current_confirmed_needs_value_and_time():
    base = "1ドルは161.95円です（2026年12月27日公表の基準レート）。"
    bare = selfcheck.assess(
        "fx", base + "公開ページでも現在値を確認しました。",
        "public_lookup_fx_rate", now=NOW)
    # Confirmation sentence alone, current value unproved: not a pass.
    assert not bare["ok"]
    assert bare["fx_split"]["current"] == "unconfirmed"
    assert "現在値未確認" in bare["reason"]
    proved = selfcheck.assess(
        "fx", base + "公開ページでも現在値を確認しました。"
        "12月28日4時30分時点で162.10円です。",
        "public_lookup_fx_rate",
        [{"title": "ドル円 現在値", "url": "https://example.invalid/fx",
          "kind": "web_page",
          "excerpt": "12月28日4時30分時点で162.10円"}], now=NOW)
    assert proved["ok"]
    assert proved["fx_split"]["current"] == "confirmed"
    assert "現在値確認済み" in proved["reason"]


def test_fx_no_rate_no_material_is_acquisition_failure():
    result = selfcheck.assess(
        "fx", "調べましたが、答えの根拠が見つかりませんでした。",
        "public_lookup_sources", [], now=NOW)
    assert not result["ok"]
    assert result["failure_class"] == "acquisition_failure"


# -- FX acquisition: fallback not starved by preferred timeout --------

def test_fx_fallback_answers_while_preferred_hangs():
    today = NOW.date().isoformat()

    class Reader:
        def __init__(self, permitted):
            self.http = self

        async def aclose(self):
            pass

        async def api(self, url):
            if "frankfurter" in url:
                await asyncio.sleep(30)
                raise AssertionError("preferred should be cancelled")
            stamp_unix = int(NOW.timestamp())
            return json.dumps({
                "result": "success", "base_code": "USD",
                "time_last_update_unix": stamp_unix,
                "rates": {"JPY": 161.9}})

    async def run():
        return await asyncio.wait_for(
            fx_rate.rate("USD", "JPY", lambda: True,
                         reader_factory=Reader),
            timeout=20)

    # Preferred source budget is 12s; the fallback must answer
    # inside it instead of starting after it.
    found = asyncio.run(run())
    assert found["rate"] == 161.9
    assert found["source_name"] == "ExchangeRate-API"
