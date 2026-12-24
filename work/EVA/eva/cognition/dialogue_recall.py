"""Bounded local recall of actual human turns and their linked replies.

Conversation context is not gated on the follow-up containing a reference
marker or sharing vocabulary with the previous turn: elliptical follow-ups
("雪は降らない？", "で、どうすればいい？") are ordinary conversation, and
deciding from the surface form whether history may be shown is what made
EVA forget the topic mid-conversation.  Instead the recent contiguous
exchange window is always supplied to the local model, together with
information obtained during those turns (public-lookup source excerpts
recorded in the reply provenance), and the model decides relevance.
Explicit period/topic recall of older turns keeps its previous behaviour.
History never leaves the local route: callers exclude it for remote chat,
and local-document / evaluation provenance stays ineligible here.
"""
from collections import defaultdict
from datetime import date, datetime, timedelta, timezone
import json
import re

from .continuity import topic_score
from .self_model import ANAPHORA
from ..perception.documents import evaluation_provenance

DAY = re.compile(r"(?P<iso>\d{4}-\d{2}-\d{2})|(?P<days>\d{1,3})日前|(?P<relative>一昨日|おととい|昨日|きのう|先週|今日)")
RECALL = re.compile(r"話|会話|言っ|言う|聞[いく]|答|質問|返事|覚え|相談|決め|約束")
REVISIT = re.compile(r"もう\s*(?:一|1|いち)?\s*(?:度|回|少し|ちょっと|ちょい)|改めて|言い換|言い直|繰り返|要約|噛み砕|かみくだ|ひとことで|つまり")
TRANSFORM = re.compile(r"(?:短|簡単|平易|易し|やさし|分かりやす|詳し|具体的|丁寧).{0,18}(?:して|説明|言っ|教え|まとめ|お願い)|続け|続き|詳しく")
REFERENT = re.compile(r"(?:さっき|ついさっき|先ほど|直前|先刻|先の|今の|前回|以前|あの|その|それ).{0,20}(?:話|点|こと|部分|件|内容|説明|どう)")
NAME_FOLLOWUP = re.compile(r"(?:[一-龯々ァ-ヺー]{2,}さん|その人).{0,16}誰|誰.{0,16}(?:[一-龯々ァ-ヺー]{2,}さん|のこと)")
EDITORIAL = re.compile(r"^(?:すみません|ごめん(?:なさい)?|悪いけど|ええと|ねえ|あの)[、，,。\s]*")

# A conversation window ends at a long silence; a window whose latest turn
# is older than this is not silently attached to a new conversation, though
# an explicit reference can still recall it through recall() below.
WINDOW_GAP = timedelta(hours=6)
WINDOW_AGE = timedelta(hours=12)
MAX_TURNS = 6
MAX_HISTORY_CHARS = 3600


def eligible(store, row):
    provenance = row.get("provenance") or {}
    return (not row.get("reply_failed") and not provenance.get("local_document")
            and not evaluation_provenance(store, provenance))


def window(text):
    match = DAY.search(text)
    if not match or not RECALL.search(text):
        return None
    today = datetime.now().astimezone().date()
    try:
        if match["iso"]:
            start, length = datetime.fromisoformat(match["iso"]).date(), 1
        elif match["relative"] == "先週":
            start, length = today - timedelta(days=today.weekday() + 7), 7
        else:
            days = int(match["days"]) if match["days"] else {
                "一昨日": 2, "おととい": 2, "昨日": 1, "きのう": 1, "今日": 0}[match["relative"]]
            start, length = today - timedelta(days=days), 1
    except (ValueError, OverflowError):
        return ("", "")
    at = datetime.combine(start, datetime.min.time())
    return tuple(value.astimezone(timezone.utc).isoformat() for value in (at, at + timedelta(days=length)))


_UNCLEAR = re.compile(r"聞き取|聞こえ|聞き違|聞き間違|読み取|文字起こし|聞き取り|部分.{0,14}曖昧")
_QUOTED_TERM = re.compile(r"[「『]([^「」『』\n]{1,40})[」』]")
_REPAIR = re.compile(
    r"^(?:(?:いや|違(?:う|います)|そうじゃなくて|だから|ごめん(?:なさい)?|あの|えっと|正しくは)[、，,。\s]*)+"
    r"(?P<replacement>[^？?！!。]{1,34}?)"
    r"(?:の(?:こと|話)(?:でした|です|だよ|ね)|って(?:言いました|言った|ことです)|でした|です|だよ)[。！!\s]*$"
)

def _voice_repair(text, turns, replies, incoming):
    if not incoming.get("provenance", {}).get("voice_transcribed") or not turns or not _REPAIR.fullmatch(text.strip()):
        return None
    key, prior = turns[0]
    if not prior.get("provenance", {}).get("voice_transcribed") or not replies[key]:
        return None
    last = replies[key][0][1]["text"]
    terms = list(dict.fromkeys(x for x in _QUOTED_TERM.findall(last) if x in prior["text"]))
    if not _UNCLEAR.search(last) or len(terms) != 1 or terms[0] in text:
        return None
    # Keep the original question, but remove the contradicted word and the
    # previous assistant's speculation from the model-facing dialogue.
    original = prior["text"][:800].replace(terms[0], "（聞き違いの箇所）")
    return [{"role": "user", "text": original}], "voice_repair"


def _parse_at(value):
    try:
        at = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return at if at.tzinfo else at.replace(tzinfo=timezone.utc)


def _turn_rows(store, before_turn, lo="", hi="9999", limit=48):
    incoming = store.get("episodes", before_turn, {}) if before_turn else {}
    bound = incoming.get("timestamp") or "9999"
    sequence = incoming.get("dialogue_sequence") or 0
    turns = [(key, row) for key, body in store.db.execute("""
        SELECT id,body FROM episodes WHERE json_extract(body,'$.kind')='dialogue'
        AND json_extract(body,'$.timestamp')>=? AND json_extract(body,'$.timestamp')<?
        AND (json_extract(body,'$.timestamp')<? OR (json_extract(body,'$.timestamp')=?
             AND json_extract(body,'$.dialogue_sequence')<?))
        ORDER BY json_extract(body,'$.timestamp') DESC, json_extract(body,'$.dialogue_sequence') DESC, id DESC LIMIT ?
        """, (lo, hi, bound, bound, sequence, limit)) if eligible(store, row := json.loads(body))]
    return turns, incoming


def _reply_rows(store, keys):
    replies = defaultdict(list)
    if not keys:
        return replies
    for key, body in store.db.execute("""
        SELECT id,body FROM episodes WHERE json_extract(body,'$.kind')='assistant'
        AND json_extract(body,'$.provenance.conversation_event') IN (SELECT value FROM json_each(?))
        ORDER BY updated DESC,id LIMIT 96
        """, (json.dumps(keys),)):
        row = json.loads(body)
        if eligible(store, row):
            replies[row["provenance"]["conversation_event"]].append((key, row))
    return replies


def _clip(text, limit):
    """Head+tail clip: the end of a long turn often carries its point."""
    if len(text) <= limit:
        return text
    if limit <= 6:
        return text[:max(0, limit)]
    head = limit * 5 // 8
    return text[:head] + "…（中略）…" + text[-(limit - head - 6):]


def _history_groups(rows):
    """Split flat history rows into exchanges (user + its replies)."""
    groups = []
    for row in rows:
        if row.get("role") == "user" or not groups:
            groups.append([row])
        else:
            groups[-1].append(row)
    return groups


def _clip_group(group, limit):
    """Clip one exchange to ``limit`` chars, shrinking rows in proportion."""
    total = sum(len(row["text"]) for row in group)
    if total <= limit:
        return group
    budgets = [max(0, limit * len(row["text"]) // total) for row in group]
    # Hand the rounding remainder to the longest rows first.
    order = sorted(range(len(group)), key=lambda i: -len(group[i]["text"]))
    for index in order:
        if sum(budgets) >= limit:
            break
        budgets[index] += 1
    return [{**row, "text": _clip(row["text"], budget)}
            for row, budget in zip(group, budgets)]


def _bound_history(rows, limit=MAX_HISTORY_CHARS, keep_first=False):
    """Enforce the total history cap on flat rows.

    Whole oldest exchanges are dropped first, never half a pair.  With
    ``keep_first`` (an explicitly recalled older exchange prepended to
    the recent window) the window's oldest exchanges go before the
    recalled one.  A single remaining exchange that still exceeds the
    cap is clipped instead of being passed through over budget.
    """
    groups = _history_groups(rows)
    total = lambda: sum(len(row["text"]) for group in groups for row in group)
    while len(groups) > (2 if keep_first else 1) and total() > limit:
        groups.pop(1 if keep_first else 0)
    if groups and total() > limit:
        if keep_first and len(groups) == 2:
            # Recalled exchange + latest exchange: clip both in
            # proportion rather than dropping either outright.
            sizes = [sum(len(row["text"]) for row in group) for group in groups]
            # A small exchange keeps its full text; the large one
            # absorbs the clipping.
            first = min(sizes[0], max(limit - sizes[1], limit // 2))
            groups = [_clip_group(groups[0], first),
                      _clip_group(groups[1], limit - first)]
        else:
            groups = [_clip_group(groups[0], limit)]
    return [row for group in groups for row in group]


def _relative_day(day, reference):
    name = {-1: "昨日", 0: "今日", 1: "明日", 2: "明後日"}.get((day - reference).days)
    return f"{name}（{day.month}月{day.day}日）" if name else f"{day.month}月{day.day}日"


def _render(chosen, replies, reference=None):
    """Chronological turns plus information obtained while answering them.

    A dated source carries its target date named relative to the current
    day, so a forecast for tomorrow is not read as a different day from
    明日 merely because it is labelled with its calendar date.
    """
    reference = reference or datetime.now(timezone(timedelta(hours=9))).date()
    groups = []
    for key, row in chosen:
        out = [{"role": "user", "text": _clip(row["text"], 800)}]
        groups.append(out)
        if replies[key]:
            answer = replies[key][0][1]
            out.append({"role": "assistant", "text": _clip(answer["text"], 800)})
            # Obtained information is part of the conversation state, not
            # only the sentence that summarised it: a follow-up may ask
            # about a detail the summary dropped.
            sources = (answer.get("provenance") or {}).get("dialogue_web_sources") or []
            for source in sources[:2]:
                if not isinstance(source, dict):
                    continue
                excerpt = " ".join(str(source.get("excerpt") or "").split())
                if not excerpt:
                    continue
                title = " ".join(str(source.get("title") or "").split())
                label = f"取得済み情報（{title}）: " if title else "取得済み情報: "
                try:
                    target = date.fromisoformat(str(source.get("forecast_date")))
                except (TypeError, ValueError):
                    target = None
                if target is not None:
                    label += f"対象日は{_relative_day(target, reference)}。"
                location = " ".join(str(source.get("location") or "").split())
                if location:
                    label += f"対象は{location}。"
                out.append({"role": "source", "text": (label + excerpt)[:700]})
    # Bound the window by dropping whole oldest exchanges, never half a
    # pair (a lone assistant reply without its question, or vice versa);
    # a single oversized exchange is clipped to the cap.
    return _bound_history([row for group in groups for row in group])


def recent(store, before_turn, *, max_turns=MAX_TURNS):
    """The recent contiguous conversation window, oldest first.

    Returns [] when there is no eligible turn, or when the latest turn is
    too old to belong to the current conversation.
    """
    turns, incoming = _turn_rows(store, before_turn, limit=48)
    if not turns:
        return []
    reference_at = _parse_at(incoming.get("timestamp")) or datetime.now(timezone.utc)
    latest_at = _parse_at(turns[0][1].get("timestamp"))
    if latest_at is None or reference_at - latest_at > WINDOW_AGE:
        return []
    window_turns = [turns[0]]
    for key, row in turns[1:]:
        if len(window_turns) >= max_turns:
            break
        newer_at = _parse_at(window_turns[-1][1].get("timestamp"))
        at = _parse_at(row.get("timestamp"))
        if at is None or newer_at is None or newer_at - at > WINDOW_GAP:
            break
        window_turns.append((key, row))
    window_turns.reverse()
    return _render(window_turns, _reply_rows(store, [key for key, _ in window_turns]),
                   reference_at.astimezone(timezone(timedelta(hours=9))).date())


def recall(store, text, before_turn):
    limited = EDITORIAL.sub("", text.strip())
    period = window(limited)
    reference = bool(ANAPHORA.match(limited) or REFERENT.search(limited) or REVISIT.search(limited)
                     or TRANSFORM.search(limited) or NAME_FOLLOWUP.search(limited))
    if period:
        lo, hi = period
    else:
        lo, hi = "", "9999"
    turns, incoming = _turn_rows(store, before_turn, lo, hi)
    if not turns:
        # A quotation tied to an instruction in this very turn is already a
        # possible referent. Avoid an unsupported missing-history inference.
        supplied = re.search(r"「[^」]+」|『[^』]+』|\"[^\"]+\"", limited)
        return [], "missing" if period or reference and not supplied else None

    replies = _reply_rows(store, [key for key, _ in turns])

    if not period:
        if repaired := _voice_repair(text, turns, replies, incoming):
            return repaired
        # Ordinary continuation: supply the recent window unconditionally.
        # Reference/topic evidence only labels the status; it no longer
        # decides whether the conversation may be remembered at all.
        window_turns = recent(store, before_turn)
        if window_turns:
            topical = any(topic_score(limited, row["text"]) >= .22 for row in window_turns)
            # An explicit reference to an older topic must reach that
            # exchange even when the recent window is about something
            # else: prepend the best-matching older exchange.
            if reference or not topical:
                scores = {key: max([topic_score(limited, row["text"]),
                                    *(topic_score(limited, a["text"])
                                      for _, a in replies[key])])
                          for key, row in turns}
                best_key, best_row = max(turns, key=lambda item: scores[item[0]])
                if scores[best_key] >= .35 and not any(
                        row["text"] == _clip(best_row["text"], 800)
                        for row in window_turns if row["role"] == "user"):
                    older = _render([(best_key, best_row)], replies)
                    # The cap covers the combined history, not each
                    # part separately.
                    return _bound_history(older + window_turns,
                                          keep_first=True), "matched"
            return window_turns, "matched" if reference or topical else "recent"

    # Topic matching includes actual answers. Recency breaks ties for topical
    # lookups, while deixis and answer transformations refer to the latest turn.
    scores = {key: max([topic_score(limited, row["text"]),
                        *(topic_score(limited, answer["text"]) for _, answer in replies[key])])
              for key, row in turns}
    ranked = sorted(turns, key=lambda item: -scores[item[0]])
    if period:
        strongest = scores[ranked[0][0]]
        if len(turns) > 1 and (strongest < .22 or strongest - scores[ranked[1][0]] < .06):
            return [], "ambiguous_period"
        chosen = ranked[:1]
    elif reference:
        if REFERENT.search(limited) and re.search(r"以前|前回|あの", limited) and scores[ranked[0][0]] < .22:
            return [], "ambiguous_topic"
        # Topic evidence can name an older turn, e.g. a paraphrased follow-up
        # that includes a specific entity. Pure editing requests never do so.
        chosen = ranked[:1] if scores[ranked[0][0]] >= .35 and not REVISIT.search(limited) else turns[:1]
    else:
        chosen = [(key, row) for key, row in ranked if scores[key] >= .22][:1]
    incoming_at = _parse_at(incoming.get("timestamp")) or datetime.now(timezone.utc)
    out = _render(chosen, replies,
                  incoming_at.astimezone(timezone(timedelta(hours=9))).date())
    return out, "matched" if out else None
