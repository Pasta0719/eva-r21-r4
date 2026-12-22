"""Bounded local recall of actual human turns and their linked replies."""
from collections import defaultdict
from datetime import datetime, timedelta, timezone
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


def recall(store, text, before_turn):
    limited = EDITORIAL.sub("", text.strip())
    period = window(limited)
    reference = bool(ANAPHORA.match(limited) or REFERENT.search(limited) or REVISIT.search(limited)
                     or TRANSFORM.search(limited) or NAME_FOLLOWUP.search(limited))
    incoming = store.get("episodes", before_turn, {}) if before_turn else {}
    bound = incoming.get("timestamp") or "9999"
    sequence = incoming.get("dialogue_sequence") or 0
    if period:
        lo, hi = period
    else:
        lo, hi = "", "9999"
    turns = [(key, row) for key, body in store.db.execute("""
        SELECT id,body FROM episodes WHERE json_extract(body,'$.kind')='dialogue'
        AND json_extract(body,'$.timestamp')>=? AND json_extract(body,'$.timestamp')<?
        AND (json_extract(body,'$.timestamp')<? OR (json_extract(body,'$.timestamp')=?
             AND json_extract(body,'$.dialogue_sequence')<?))
        ORDER BY json_extract(body,'$.timestamp') DESC, json_extract(body,'$.dialogue_sequence') DESC, id DESC LIMIT 48
        """, (lo, hi, bound, bound, sequence)) if eligible(store, row := json.loads(body))]
    if not turns:
        # A quotation tied to an instruction in this very turn is already a
        # possible referent. Avoid an unsupported missing-history inference.
        supplied = re.search(r"「[^」]+」|『[^』]+』|\"[^\"]+\"", limited)
        return [], "missing" if period or reference and not supplied else None

    keys = [key for key, _ in turns]
    replies = defaultdict(list)
    for key, body in store.db.execute("""
        SELECT id,body FROM episodes WHERE json_extract(body,'$.kind')='assistant'
        AND json_extract(body,'$.provenance.conversation_event') IN (SELECT value FROM json_each(?))
        ORDER BY updated DESC,id LIMIT 96
        """, (json.dumps(keys),)):
        row = json.loads(body)
        if eligible(store, row):
            replies[row["provenance"]["conversation_event"]].append((key, row))

    if not period:
        if repaired := _voice_repair(text, turns, replies, incoming):
            return repaired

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
    out = []
    for key, row in chosen:
        out.append({"role": "user", "text": row["text"][:800]})
        if replies[key]:
            out.append({"role": "assistant", "text": replies[key][0][1]["text"][:800]})
    return out, "matched" if out else None
