"""Private discourse referents. Titles or basenames never replace observation identities."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

from ..perception.documents import FOLLOW, bare_scope_text, find_document, positive_file_refs

# These mark scope, not specific question-and-answer pairs.
RETURN = re.compile(r"^(?:前(?:の|に|回)|以前(?:の|に)|さっき|先ほど).{0,24}(?:戻|話|資料|やつ|件|続)|"
                    r"(?:話|資料)に戻(?:る|って)|\bback to (?:the )?(?:previous|earlier)\b", re.I)
PREVIOUS = re.compile(r"(?:更新前|改版前|前の版|以前の版|ひとつ前の版|ひとつ前の観測|"
                      r"previous (?:version|revision)|older revision)", re.I)
DENIAL = re.compile(r"^(?:資料|ソース|ファイル)(?:の話)?ではなく|(?:ではなく|じゃなく|は不要|は省いて)")
SPECIFIC = re.compile(r"\b[A-Za-z][\w]*\.[A-Za-z0-9_]+\b", re.ASCII)
SOURCE_PROBE = re.compile(r"ソース|定義|構造|関数|クラス|資料|記述|本文|見せた|観測|コード|実装|対象|それ|やつ|項目|実行記録|処理結果|"
                          r"\b(?:definition|function|code|document|it|that)\b", re.I)
OWN_SCOPE = re.compile(r"(?:世代|DNA|ゲノム|進化|感情|性格)[^。！？]{0,10}(?:教え|何|確認|？|\?)", re.I)
PERIOD = re.compile(r"(先週|先月|昨年|\d{4}[-/年]\d{1,2}(?:[-/月]\d{1,2}日?)?月?)(?:[のに]|時点で)?"
                    r"[^。！？]{0,12}(?:読ん|観測|取り込|拾っ|見た|版)")
LIMIT = 8

@dataclass(frozen=True)
class Resolution:
    document: dict | None
    issue: str | None = None
    previous_query: str = ""
    explicit: tuple[str, ...] = ()


def _focus(state):
    visits = state.get("visits", [])
    active = list(state.get("active", []))
    if not visits and state.get("id"):
        visits = [{"ids": [state["id"]], "query": state.get("query", "")}]
        active = [state["id"]]
    return visits, active


def update_focus(state, identities, query, turn_id):
    visits, _ = _focus(state)
    ids = list(dict.fromkeys(identities))[:LIMIT]
    visits = list(visits)
    if ids:
        item = {"ids": ids, "query": bare_scope_text(query)[:550], "turn_id": turn_id}
        if not visits or visits[0].get("ids") != ids:
            visits.insert(0, item)
        else:
            # Keep the substantive anchor while users ask short follow-ups.
            if positive_file_refs_in_text(query):
                visits[0] = item
    return {"active": ids, "visits": visits[:LIMIT]}


def positive_file_refs_in_text(text):
    # A positive lexical marker only determines whether to refresh the query
    # anchor, never which evidence record wins.
    return bool(SPECIFIC.search(bare_scope_text(text)))


def _earlier(store, row):
    if not row.get("origin") or not row.get("sha256"):
        return None
    candidates = sorted(
        (r for _, r in store.rows("observed_documents", 120, origin=row["origin"], status="complete")
         if r["stages"].get("waiting", "") < row["stages"].get("waiting", "")
         and r.get("sha256") and r["sha256"] != row["sha256"]),
        key=lambda r:(r["stages"]["waiting"],r["id"]), reverse=True)
    return candidates[0] if candidates else None


def _date_window(label):
    today = datetime.now().astimezone().date()
    if label == "先週":
        end = today - timedelta(days=today.weekday())
        return end - timedelta(days=7), end
    if label == "先月":
        end = today.replace(day=1)
        return (end - timedelta(days=1)).replace(day=1), end
    if label == "昨年":
        return today.replace(year=today.year-1,month=1,day=1), today.replace(month=1,day=1)
    parts = [int(x) for x in re.findall(r"\d+", label)]
    try:
        start = today.replace(year=parts[0], month=parts[1], day=parts[2] if len(parts)==3 else 1)
        if len(parts)==3:
            return start, start + timedelta(days=1)
        end = (start + timedelta(days=32)).replace(day=1)
        return start,end
    except (IndexError, ValueError, OverflowError):
        return None


def _at_period(store, row, label):
    span = _date_window(label)
    if not span or not row.get("origin"):
        return None
    start,end=span
    distinct={}
    for _,item in store.rows("observed_documents",200,origin=row["origin"],status="complete"):
        try:
            observed = datetime.fromisoformat(item["stages"]["read"]).astimezone().date()
        except (ValueError, KeyError):
            continue
        if start <= observed < end:
            distinct.setdefault(item.get("sha256"),item)
    return next(iter(distinct.values())) if len(distinct)==1 else None


def resolve(store, text, state):
    text = bare_scope_text(text)
    declared = tuple(positive_file_refs(text, store))
    document, issue = find_document(store, text)
    visits, active = _focus(state)
    older_version = PREVIOUS.search(text) and not DENIAL.search(text)
    def asserted(match):
        tail = text[match.end():].split("。",1)[0][:12]
        return not re.search(r"(?:版)?(?:ではなく|じゃなく|は不要|は除外|は省い)",tail)
    historical = next((m for m in PERIOD.finditer(text) if asserted(m)), None)
    explicit_return = RETURN.search(text) and SOURCE_PROBE.search(text) and not OWN_SCOPE.search(text)
    contextual = FOLLOW.search(text) and SOURCE_PROBE.search(text) and not OWN_SCOPE.search(text)
    if not declared and not document and not issue and (explicit_return or contextual or older_version):
        ids = active if active else ((visits[0]["ids"] if visits else []) if explicit_return else [])
        if len(ids) > 1:
            names = [store.get("observed_documents", key, {}).get("filename") for key in ids]
            names = [name for name in names if name]
            return Resolution(None, "前の話で複数の資料を参照しました。どちらですか：" + "、".join(names))
        if len(ids) == 1:
            document = store.get("observed_documents", ids[0])
            if not document:
                return Resolution(None, "前の話で参照した資料は、保存された観測からは確認できません。")
    if document and historical:
        requested = _at_period(store, document, historical.group(1))
        if not requested:
            return Resolution(None, f"{document['filename']}：指定された時期の別の観測版は確認できません。")
        return Resolution(requested, previous_query="", explicit=declared)
    if document and older_version:
        older = _earlier(store, document)
        if not older:
            return Resolution(None, f"{document['filename']} の別の観測版は確認できません。")
        return Resolution(older, previous_query="", explicit=declared)
    if document and not declared:
        prior = next((r.get("query","") for r in visits if document["id"] in r.get("ids", [])), "")
        return Resolution(document, issue, prior, declared)
    return Resolution(document, issue, explicit=declared)
