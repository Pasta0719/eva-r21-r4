"""Startup self-check of the three real-machine dialogue routes.

The owner should not have to ask three questions and paste the answers
back before anyone knows whether a fresh build works on the real
machine.  Once per daily start, EVA itself asks the same three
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

The weather question names the region EVA already knows
(the settled weather region, else the region of the owner's recent
turns), however long ago it was settled.  Asked bare at startup,
the route quite correctly answers with a clarification question
once the conversation context has expired (twelve hours), so the
check failed every morning after a quiet night even though the
route was healthy -- a failure record that says nothing about the
route is worse than no record.  Only the region name itself travels
into the question.  With no known region the bare question is
asked and the clarification is recorded as the failure it is.

Facility opening-hours questions are deliberately not part of
this check: they are answered through the visible browser in a
real conversation, and re-checking one at every startup only
recorded search-engine pacing as a route failure.
"""
from __future__ import annotations

import asyncio
import os
import re
import time

from .kernel import now
from .research.public_lane import publish

# The direct-data routes (FX, weather, headline feeds) are the
# whole check.  The FX question asks for the published reference
# rate, not the current value: a self-check that searches for the
# current value every startup spends the search engines' pacing
# budget (and worsens their restrictions) to re-prove a route the
# reference rate already proves.  The record splits the two --
# 基準レート合格 / 現在値未確認 -- so "obtained" is never read as
# "answered the current-value question".
CHECKS = (
    {"id": "fx", "label": "為替の基準レート",
     "question": "ドル円相場の基準レートを調べて教えて"},
    {"id": "weather", "label": "天気",
     "question": "明日の天気はどう？"},
    {"id": "news", "label": "話題ありニュース",
     "question": "野球のニュース教えて"},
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
}

# A settled region as the weather route stores it （練馬区,
# 東京都練馬区, 東京都) or as a recent turn names it.  Anything else
# (a fragment, a facility, a person's name) is not put into a
# question EVA asks itself.
_REGION_SHAPE = re.compile(
    r"^(?:[一-龯々]{2,4}(?:都|道|府|県))?[一-龯々]{1,6}(?:市|区|町|村)$"
    r"|^[一-龯々]{2,4}(?:都|道|府|県)$")
_REGION_IN_TEXT = re.compile(
    r"(?:[一-龯々]{2,4}?(?:都|道|府|県))?"
    r"([一-龯々]{1,6}?(?:市|区|町|村))"
    r"(?=立|の|に|へ|は|が|と|や|も|から|、|。|\s|$)"
    r"|([一-龯々]{2,4}?(?:都|道|府|県))"
    r"(?=立|の|に|へ|は|が|と|や|も|から|、|。|\s|$)")
_REGION_JUNK = {"市立", "区立", "町立", "村立", "県立", "都立", "国立"}


def _known_region(app):
    """The region EVA already answers for, or "" when none is known.

    The settled weather region first (it survives in the store after
    the conversation window expires), then the newest owner turn
    that names exactly one region.  A turn naming several regions
    is ambiguous and settles nothing.
    """
    store = getattr(app, "store", None)
    if store is None:
        return ""
    try:
        state = store.get("operational", "dialogue-weather", {}) or {}
    except Exception:
        state = {}
    place = state.get("place") if isinstance(state, dict) else ""
    if isinstance(place, str) and _REGION_SHAPE.fullmatch(place.strip()):
        return place.strip()
    rows = getattr(store, "rows", None)
    if rows is None:
        return ""
    try:
        turns = rows("episodes", 12, kind="dialogue")
    except Exception:
        return ""
    for _key, row in turns or []:
        if not isinstance(row, dict):
            continue
        found = []
        for match in _REGION_IN_TEXT.finditer(str(row.get("text") or "")):
            name = match[1] or match[2]
            if name in _REGION_JUNK or len(name) < 2:
                continue
            if name not in found:
                found.append(name)
        if len(found) == 1:
            return found[0]
        if len(found) > 1:
            return ""
    return ""


def _question(check, region):
    if region and check["id"] == "weather":
        return f"{region}の明日の天気はどう？"
    return check["question"]


class _Trace:
    """Collect retrieval stages; a self-check turn has no dialogue
    trace row of its own, so nothing is written to the store."""

    def __init__(self):
        self.stages = []

    def stage(self, *args, **kwargs):
        self.stages.append((args, kwargs))

    def record(self):
        """The stages as bounded JSON-safe rows for selfcheck.json.

        Without them the record shows only the final sentence: which
        provider answered, which candidates failed and why, and
        whether synthesis was rejected all sat in a trace nobody
        could read afterwards.
        """
        rows = []
        for args, kwargs in self.stages[:20]:
            row = {"stage": " ".join(str(arg) for arg in args)[:120]}
            for key, value in kwargs.items():
                row[str(key)[:40]] = str(value)[:300]
            rows.append(row)
        return rows


# Bigrams that appear in headlines of every topic; sharing only
# these with a source title says nothing about the answer being
# about that source.
_NEWS_GENERIC_BIGRAMS = {
    "今日", "明日", "昨日", "今年", "日本", "発表", "見出", "出し",
    "最新", "情報", "午前", "午後", "記者", "会見", "速報", "話題",
    "ニュ", "ュー", "ース",
}
_CONTENT_RUN = re.compile(r"[一-龯々]{2,}|[ァ-ヶー]{2,}|[A-Za-z0-9]{2,}")


def _news_answer_matches_sources(text, sources):
    """Whether a synthesised news answer is about its sources.

    Topic news is answered by synthesis, not by quoting headlines:
    「巨人の前監督だった阿部さんが、編成の役職で球団に戻ってくる
    んだって」 carries neither 「」 nor the word 野球, yet it is
    plainly the obtained baseball headlines retold.  Requiring the
    quote marks or the topic word failed exactly that healthy
    shape.  What proves the route worked is obtained sources plus
    an answer sharing their content: a non-generic two-character
    piece of a source title （巨人, 阿部, 監督, 編成…) appearing in
    the answer.  An empty, generic, or off-topic answer shares
    none and still fails.
    """
    for source in sources or ():
        if not isinstance(source, dict):
            continue
        title = str(source.get("title") or "")
        for run in _CONTENT_RUN.findall(title):
            for index in range(len(run) - 1):
                bigram = run[index:index + 2]
                if bigram in _NEWS_GENERIC_BIGRAMS:
                    continue
                if bigram in text:
                    return True
    return False


def _news_topic_sources(sources, topic="野球"):
    """Sources that are actually about the asked topic.

    A category feed is only a candidate pool: a sports headline
    about wrestling is not baseball news, however it was obtained.
    A source is on-topic when its title or excerpt names the topic
    （プロ野球の巨人は…), or when it shares a distinctive piece with
    such a seed source -- related words are widened from the
    headlines actually read （巨人, 阿部…), not from a fixed list.
    The answer claiming the topic is not evidence; the sources are.
    """
    rows = [row for row in sources or () if isinstance(row, dict)]
    def haystack(row):
        return f"{row.get('title') or ''} {row.get('excerpt') or ''}"
    seeds = [row for row in rows if topic in haystack(row)]
    if not seeds:
        return []
    related = set()
    for row in seeds:
        for run in _CONTENT_RUN.findall(str(row.get("title") or "")):
            for index in range(len(run) - 1):
                bigram = run[index:index + 2]
                if bigram not in _NEWS_GENERIC_BIGRAMS \
                        and bigram not in topic:
                    related.add(bigram)
    return [row for row in rows
            if row in seeds
            or any(bigram in haystack(row) for bigram in related)]


def judge(check_id, answer, route, sources=()):
    """(ok, reason) for one check answer.

    A check passes when the answer the owner would have seen
    carries the thing that was asked for, obtained from a source.
    An optional step failing on top of that -- the current-value
    page check beside a published reference rate, headline listing
    instead of synthesis, a quoted passage instead of a summarised
    answer -- is recorded in the reason, not counted as the route
    failing: a synthesis failure beside obtained material is
    already visible in the answer and the trace.
    A clarification question, an unavailable notice, or an answer
    missing the thing asked about is a failure, never a pass.
    """
    text = (answer or "").strip()
    if not text:
        return False, "答えが空でした"
    if route in {"public_lookup_unavailable",
                 "public_lookup_clarification"}:
        return False, text[:200]
    failed = [phrase for phrase in _FAIL_PHRASES if phrase in text]
    if check_id == "fx" and re.search(
            r"1ドルは\s*\d+(?:[.,]\d+)?\s*円|ドル.{0,12}\d+(?:[.,]\d+)?\s*円",
            text):
        # The reference rate was read and stated.  Split the record:
        # reference-rate pass is not current-value confirmation.
        if "公開ページでも現在値を確認しました" in text:
            return True, "基準レート合格／現在値確認済み"
        if failed or "現在値も確認に行きましたが" in text:
            return True, ("基準レート合格／現在値未確認"
                          "（公開ページでの現在値確認はできませんでした）")
        return True, ("基準レート合格／現在値未確認"
                      "（自己点検では現在値検索をしません）")
    if check_id == "news":
        # Topic match is part of the check: quoted or synthesised
        # headlines from the category pool that are not about the
        # asked topic （野球の質問にレスリングの見出し) are a failure,
        # not a pass.  Narrowing happens in the route; this is the
        # record-side guard so the two cannot drift apart.
        sources = _news_topic_sources(sources)
        if not sources:
            # A news answer with no obtained source proves nothing
            # about the feed/search route, however topical it reads:
            # it could be the model answering from memory.
            return False, f"話題に合う出典がありません: {text[:200]}"
        if "「" in text and "」" in text:
            # Headlines themselves, with their sources: a category
            # headline about 巨人 need not contain the word 野球, and
            # requiring it failed the check on exactly the headlines
            # the category feeds exist to return.
            if failed:
                return True, "見出しは取れましたが、答えにまとめられませんでした"
            return True, ""
        if _news_answer_matches_sources(text, sources):
            # Synthesised from the obtained headlines: no quote
            # marks and no topic word required, as long as the
            # answer is actually about those sources.
            if failed:
                return True, "見出しは取れましたが、答えにまとめられませんでした"
            return True, ""
        if failed:
            return False, text[:200]
        return False, f"答えに必要な内容がありません: {text[:200]}"
    if failed:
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
    """Run the three checks once, publishing progress after each.

    Returns the final record (also written to ``selfcheck.json``).
    Never raises for a failed check: the failure is the record.
    """
    if respond_fn is None:
        from .cognition.dialogue_web import respond as respond_fn
    from .cognition.context import Bundle

    daily = app.daily
    region = _known_region(app)
    record = {"format": "eva-selfcheck/1", "at": now(),
              "instance": daily.instance, "overall": "running",
              "region": region, "checks": []}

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
        question = _question(check, region)
        bundle = Bundle(query=question)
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
        sources = [
            {"title": row.get("title"), "url": row.get("url"),
             "source_name": row.get("source_name"),
             "excerpt": (str(row.get("excerpt") or "") + " "
                         + str(row.get("context_excerpt")
                               or ""))[:600]}
            for row in bundle.provenance.get("dialogue_web_sources", [])
            if isinstance(row, dict)][:5]
        if route and not route.startswith("error:"):
            ok, reason = judge(check["id"], answer, route, sources)
        record["checks"].append({
            "id": check["id"], "label": check["label"],
            "question": question, "ok": ok, "route": route,
            "reason": reason, "answer": (answer or "")[:500],
            "sources": sources, "trace": trace.record(),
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
                            "バックグラウンド動作がオフか、"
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
