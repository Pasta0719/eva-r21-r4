"""Controller-owned cognitive lineage and evidence selection; no model privileges."""
from __future__ import annotations
import re
import unicodedata

# Typed artifact and the upstream artifacts it may develop.
FLOW = {
    "Association": ("connection", ()),
    "Curiosity": ("question", ("connection",)),
    "Criticism": ("source_check", ("question",)),
    "Reflection": ("retrospective", ("source_check", "connection")),
    "Imagination": ("hypothesis", ("source_check", "question")),
    "Planning": ("next_step", ("hypothesis", "retrospective", "question")),
    "Metacognition": ("evaluation", ("next_step", "source_check")),
}
MOTIVE = re.compile(r"(なぜ|どうして|きっかけ|発端|何が.*(?:始|動機)|経緯|調べ始め|動機)")
_SELF_ACTIVITY = re.compile(r"(研究|活動|調べ|関心|目的|能力|始め|取り組|学ん|自発)")
_KANA = re.compile(r"[ぁ-ゖァ-ヺ]")
# Simplified forms not used as standard Japanese prose. Original quotations are stored separately.
_NON_JA = re.compile("[业产这进过观认证语变绿际资维习测较结转门问间为发应领译链仅图标识论众险网续电击样项历优汇课练术逻辑质]")
def foreign_prose(text):
    # Original quotes are allowed; supplementary prose is checked independently.
    prose = re.sub(r"「[^」]{1,140}」|『[^』]{1,140}』|“[^”]{1,140}”", "", str(text))
    return bool(_NON_JA.search(prose))


def source_language_carryover(text, sources):
    if foreign_prose(text):
        return True
    clean=re.sub(r"「[^」]{1,140}」|『[^』]{1,140}』|“[^”]{1,140}”", "", str(text))
    for original in sources:
        if not foreign_prose(original):
            continue
        # Shared long Han runs in non-Japanese source excerpts are treated as quotes,
        # not as suitable localized internal prose.
        for span in re.findall(r"[一-龯]{5,}", str(original)[:2000]):
            if any(span[i:i+5] in clean for i in range(len(span)-4)):
                return True
    return False

def japanese_prose(text):
    if not isinstance(text, str):
        return False
    return bool(_KANA.search(text)) and not foreign_prose(text)

def localized_reply(text):
    """Keep original quotes/code, omit unlocalized narration rather than presenting it as EVA's thoughts."""
    keep=[]
    in_code=False
    skipped=False
    for line in text.splitlines():
        if line.strip().startswith("```"):
            in_code=not in_code
            keep.append(line)
            continue
        if not in_code and foreign_prose(line):
            skipped=True
            continue
        keep.append(line)
    value="\n".join(keep).strip()
    if skipped:
        return (value+"\n" if value else "")+"日本語として確認できなかった説明は省きました。"
    return text

def key(text):
    # Preserve words and CJK characters, ignoring spacing and punctuation only.
    return "".join(c for c in unicodedata.normalize("NFKC", text or "").casefold() if c.isalnum())

def topic_score(query, value):
    def pairs(s):
        s = key(s)
        return {s[i:i+2] for i in range(len(s)-1)}
    q, v = pairs(query), pairs(value)
    return len(q & v) / max(1, min(len(q), len(v)))

def role_parents(name, previous, contributions, labels):
    _, expected = FLOW[name]
    prior = [r for r in previous if not r.get("suppressed") and r.get("artifact") in expected
             and set(r.get("labels", [])) & labels and r.get("artifact_id")]
    current = [r for r in contributions if r.get("artifact") in expected and not r.get("suppressed")]
    return (prior[-2:] + current[-3:])[-3:]

def overlap(a, b):
    a, b = key(a), key(b)
    if not a or not b:
        return 0.
    if a == b:
        return 1.
    def grams(s):return {s[i:i+3] for i in range(len(s)-2)}
    x,y=grams(a),grams(b)
    return len(x & y) / max(1, len(x | y))

def history_records(store, query, local):
    out=[]
    for gid, goal in store.rows("goals", 90):
        if not local and goal.get("private", True):
            continue
        origins=goal.get("originating_events", [])
        if not origins:
            continue
        event=store.get("events", origins[0], {})
        if not event or not local and event.get("provenance", {}).get("private", True):
            continue
        outcomes=[v for v in goal.get("outcomes", []) if not v.get("error") and v.get("result_ids")]
        out.append({"id":gid,"description":goal["description"],"status":goal["status"],
            "origin":event["id"],"origin_type":event["event_type"],"source":event.get("source", ""),
            "origin_excerpt":str(event.get("content", {}).get("text", ""))[:180],
            "thought_id":outcomes[-1]["thought_id"] if outcomes else None,
            "result_ids":outcomes[-1]["result_ids"][:4] if local and outcomes else []})
    return sorted(out,key=lambda r:-topic_score(query,r["description"]))[:4]

def explain_motive(query, records):
    if not MOTIVE.search(query) or not _SELF_ACTIVITY.search(query):
        return None
    matches=[r for r in records if topic_score(query,r["description"])>=.12]
    if not matches:
        return "その活動を始めたきっかけは、照合できる記録からは特定できません。"
    a=matches[0]
    if len(matches)>1 and abs(topic_score(query,a["description"])-topic_score(query,matches[1]["description"]))<.05:
        return "該当しそうな活動が複数あり、どの活動の経緯か記録からは一つに絞れません。"
    origin={"dialogue":"会話の記録","research_result":"先行研究の結果","research_followup":"先行研究から残った問い","activity_result":"自律活動の結果","observation":"観測記録"}.get(a["origin_type"],"活動記録")
    impact=(f"。結果の証跡が付いた活動は {a['thought_id'][:8]} です" if a["thought_id"] else "。結果の証跡はまだ確認できません")
    return f"「{a['description']}」は、記録上では{origin}（{a['origin'][:8]}）から始まりました{impact}。"
