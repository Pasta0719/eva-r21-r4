"""Startup self-check of the four real-machine dialogue routes.

The owner should not have to ask four questions and paste the answers
back before anyone knows whether a fresh build works on the real
machine.  Once per daily start, EVA itself asks the same four
questions through the same public-lookup route a conversation turn
uses (``cognition.dialogue_web.respond``) and records the outcome in
``selfcheck.json`` in the profile directory, so the result -- pass,
fail, and the reason -- can be read from the state file without the
owner doing anything.

The checks deliberately bypass ``app.chat``: no episode, emotion,
focus, or learning signal is recorded for a question the owner never
asked.  Only the lookup itself runs, with its own pacing, permission
checks, and failure reasons.  Checks run sequentially with a pause
between them so the dedicated-browser search interval is respected,
and they wait while a real conversation turn is in flight instead of
competing with it for the model.
"""
from __future__ import annotations

import asyncio
import os
import re
import time

from .kernel import now
from .research.public_lane import publish

# Order matters for pacing: the direct-data routes (FX, weather,
# headline feeds) go first and the dedicated-browser search (library)
# last, so at most one check normally touches the search gate.
CHECKS = (
    {"id": "fx", "label": "明確な為替質問",
     "question": "現時点のドル円相場を調べて教えて"},
    {"id": "weather", "label": "天気",
     "question": "明日の天気はどう？"},
    {"id": "news", "label": "話題ありニュース",
     "question": "野球のニュース教えて"},
    {"id": "library", "label": "図書館の開館時間",
     "question": "図書館の開館時間を教えて"},
)

_FAIL_PHRASES = (
    "確認できませんでした",
    "資料に答えの根拠が見つかりませんでした",
    "公開情報を確認できませんでした",
    "調べる設定がオフ",
    "どこの",
    "何日の天気",
    "どこの天気",
)

_EXPECT = {
    "fx": (r"ドル", r"円", r"\d"),
    "weather": (r"天気|晴|雨|曇|雪|気温|℃|度",),
    "news": (r"野球",),
    "library": (r"図書館", r"開館|閉館|\d{1,2}[:：]\d{2}|\d{1,2}時"),
}


class _Trace:
    """Collect retrieval stages; a self-check turn has no dialogue
    trace row of its own, so nothing is written to the store."""

    def __init__(self):
        self.stages = []

    def stage(self, *args, **kwargs):
        self.stages.append((args, kwargs))


def judge(check_id, answer, route):
    """(ok, reason) for one check answer.  Pure and conservative: a
    failure notice, a clarification question, or an answer missing
    the thing that was asked about is a failure with that reason,
    never a pass."""
    text = (answer or "").strip()
    if not text:
        return False, "答えが空でした"
    if route in {"public_lookup_unavailable",
                 "public_lookup_clarification"}:
        return False, text[:200]
    for phrase in _FAIL_PHRASES:
        if phrase in text:
            return False, text[:200]
    missing = [pattern for pattern in _EXPECT.get(check_id, ())
               if not re.search(pattern, text)]
    if missing:
        return False, f"答えに必要な内容がありません: {text[:200]}"
    return True, ""


def enabled(app):
    """Self-check only where it can mean something: a daily profile
    with public lookup permitted.  EVA_SELFCHECK=0 turns it off."""
    if os.environ.get("EVA_SELFCHECK", "").strip().lower() in {
            "0", "false", "off", "no"}:
        return False
    daily = getattr(app, "daily", None)
    if daily is None or getattr(daily, "web_frontend", None) is None:
        return False
    if getattr(daily, "protected_training", None) is not None:
        return False
    if not app.settings.get("background_enabled"):
        return False
    return app.store.get("permissions", "web", {}).get("enabled") is True


async def _wait_for_quiet(app, sleep):
    # A real conversation turn outranks the self-check: wait for it
    # instead of queueing model work in front of the owner.  The
    # wait is bounded by app shutdown, not by a retry count.
    while not app.closed and getattr(app, "chat_pending", None):
        await sleep(2)


async def run_checks(app, *, respond_fn=None, pacing_seconds=13.0,
                     sleep=asyncio.sleep, publish_fn=None,
                     check_timeout_seconds=240.0):
    """Run the four checks once, publishing progress after each.

    Returns the final record (also written to ``selfcheck.json``).
    Never raises for a failed check: the failure is the record.
    """
    if respond_fn is None:
        from .cognition.dialogue_web import respond as respond_fn
    from .cognition.context import Bundle

    daily = app.daily
    record = {"format": "eva-selfcheck/1", "at": now(),
              "instance": daily.instance, "overall": "running",
              "checks": []}

    def emit():
        # Recording is best-effort: a selfcheck.json that cannot be
        # written (read-only profile, full disk) must not abort the
        # remaining checks or the startup around them.  The failure
        # rides in the record itself, and the in-memory state the
        # screen reads is set either way.
        daily.selfcheck_state = record
        try:
            if publish_fn is not None:
                publish_fn(record)
            else:
                publish(daily.directory / "selfcheck.json", record)
        except Exception as exc:
            record["record_error"] = f"{type(exc).__name__}: {exc}"[:300]
            daily.selfcheck_state = record

    emit()
    for index, check in enumerate(CHECKS):
        if app.closed:
            record["overall"] = "interrupted"
            emit()
            return record
        if index and pacing_seconds:
            # Respect the dedicated-browser search interval between
            # checks instead of tripping it and recording a pacing
            # refusal as a route failure.
            await sleep(pacing_seconds)
        await _wait_for_quiet(app, sleep)
        bundle = Bundle(query=check["question"])
        trace = _Trace()
        began = time.monotonic()
        try:
            # Bounded per check: a lookup that never answers must
            # become a recorded failure, not a self-check stuck on
            # "running" for the whole session.  The internal routes
            # time out well inside this; it is the backstop.
            found = await asyncio.wait_for(
                respond_fn(app, bundle, f"selfcheck:{check['id']}", trace),
                timeout=check_timeout_seconds)
            if found is None:
                answer, route = "", "no_route"
            else:
                answer, route = found
        except Exception as exc:  # the failure is the record
            answer, route = "", f"error:{type(exc).__name__}"
            ok = False
            reason = (f"時間切れです（{check_timeout_seconds:.0f}秒）"
                      if isinstance(exc, TimeoutError)
                      else f"{type(exc).__name__}: {exc}"[:300])
        else:
            ok, reason = judge(check["id"], answer, route)
        sources = [
            {"title": row.get("title"), "url": row.get("url")}
            for row in bundle.provenance.get("dialogue_web_sources", [])
            if isinstance(row, dict)][:5]
        record["checks"].append({
            "id": check["id"], "label": check["label"],
            "question": check["question"], "ok": ok, "route": route,
            "reason": reason, "answer": (answer or "")[:500],
            "sources": sources,
            "elapsed_ms": int((time.monotonic() - began) * 1000),
        })
        emit()
    record["overall"] = ("pass" if all(c["ok"] for c in record["checks"])
                         else "fail")
    record["finished_at"] = now()
    emit()
    return record


async def run_once(app, *, delay_seconds=20.0, sleep=asyncio.sleep):
    """Startup entry point: let the model/backend settle, then check.

    A disabled or unpermitted configuration records why instead of
    silently doing nothing, so the state file never looks like a
    pass that never ran.
    """
    daily = app.daily
    if not enabled(app):
        record = {"format": "eva-selfcheck/1", "at": now(),
                  "instance": daily.instance, "overall": "skipped",
                  "reason": "公開情報の調査が許可されていないか、"
                            "EVA_SELFCHECK=0 で止められています",
                  "checks": []}
        daily.selfcheck_state = record
        try:
            publish(daily.directory / "selfcheck.json", record)
        except Exception as exc:
            record["record_error"] = f"{type(exc).__name__}: {exc}"[:300]
        return record
    await sleep(delay_seconds)
    if app.closed:
        return None
    return await run_checks(app, sleep=sleep)
