"""Practical verification of adopted skills on real-data tables.

Adoption proof stays exactly as it was: the unseen synthetic (symbol)
test decides whether a capability is new.  This module adds the second
gate the owner asked for on 2026-12-27: an adopted skill must also
solve cases built from real tabular data (real entity names and real
values) before it may be called 実用確認済み (practically verified).
Both gates passing is what "verified" means here; the symbol proof
alone leaves a skill 採用済み・実用未確認.

How a case is built, without giving the conclusion away:

* The supply side here is a small set of public real-data tables
  (prefectures, countries, chemical elements) with their source URLs.
  A dataset whose source page EVA has already seen in dialogue
  (observed_documents / research_sources) is excluded.
* Cases render table rows as documents.  Raw prose is first tabulated
  into fact lines (``tabulate_prose``; a model callable may be passed
  as the tabulator, otherwise a deterministic prose tabulator reads
  common Japanese fact phrasings beyond the three mechanism forms),
  and the skill then computes over the table -- model/mechanism reads,
  skill calculates.
* The expected answer is computed from the table structure by the
  oracle functions below, never by running the skill or the mechanism
  operations the skill is built from.
* A miss is recorded and returned to the learning candidates as a
  pending signal candidate, so "cannot use it on real data" becomes
  the next learning task instead of a silent label.

Honest limits: the tables are real, but the documents are rendered
from them, and real data can never prove the model had not seen it.
That is why proof stays with the symbol test and this gate only
measures practical use.  Skills whose shape has no real-data case
builder are recorded ``unmeasured``, never ``missed``.
"""
from __future__ import annotations

import hashlib
import re

from ..dsl import execute
from ..kernel import digest, now

STATUS_UNVERIFIED = "unverified"
STATUS_VERIFIED = "verified"
STATUS_MISSED = "missed"
STATUS_UNMEASURED = "unmeasured"

# Public real-data tables.  Values are stable public facts; each
# dataset names its source so a source EVA already saw in dialogue can
# be excluded.  Entity/attribute/value strings avoid whitespace and
# Japanese punctuation so they survive document rendering intact.
DATASETS = (
    {
        "id": "prefectures",
        "source_url": "https://www.soumu.go.jp/main_sosiki/jichi_gyousei/bunken/chihoukoukyoudantai_kubun.html",
        "source_name": "総務省 地方公共団体区分",
        "attrs": ("県庁所在地", "地方"),
        "rows": (
            ("北海道", {"県庁所在地": "札幌市", "地方": "北海道"}),
            ("青森県", {"県庁所在地": "青森市", "地方": "東北"}),
            ("宮城県", {"県庁所在地": "仙台市", "地方": "東北"}),
            ("東京都", {"県庁所在地": "新宿区", "地方": "関東"}),
            ("神奈川県", {"県庁所在地": "横浜市", "地方": "関東"}),
            ("愛知県", {"県庁所在地": "名古屋市", "地方": "中部"}),
            ("大阪府", {"県庁所在地": "大阪市", "地方": "近畿"}),
            ("京都府", {"県庁所在地": "京都市", "地方": "近畿"}),
            ("広島県", {"県庁所在地": "広島市", "地方": "中国"}),
            ("福岡県", {"県庁所在地": "福岡市", "地方": "九州"}),
            ("沖縄県", {"県庁所在地": "那覇市", "地方": "九州"}),
            ("新潟県", {"県庁所在地": "新潟市", "地方": "中部"}),
        ),
    },
    {
        "id": "countries",
        "source_url": "https://www.mofa.go.jp/mofaj/area/index.html",
        "source_name": "外務省 国・地域",
        "attrs": ("首都", "通貨"),
        "rows": (
            ("日本", {"首都": "東京", "通貨": "円"}),
            ("韓国", {"首都": "ソウル", "通貨": "ウォン"}),
            ("中国", {"首都": "北京", "通貨": "元"}),
            ("タイ", {"首都": "バンコク", "通貨": "バーツ"}),
            ("インド", {"首都": "ニューデリー", "通貨": "ルピー"}),
            ("フランス", {"首都": "パリ", "通貨": "ユーロ"}),
            ("ドイツ", {"首都": "ベルリン", "通貨": "ユーロ"}),
            ("イタリア", {"首都": "ローマ", "通貨": "ユーロ"}),
            ("イギリス", {"首都": "ロンドン", "通貨": "ポンド"}),
            ("アメリカ", {"首都": "ワシントン", "通貨": "ドル"}),
            ("カナダ", {"首都": "オタワ", "通貨": "カナダドル"}),
            ("オーストラリア", {"首都": "キャンベラ", "通貨": "オーストラリアドル"}),
        ),
    },
    {
        "id": "elements",
        "source_url": "https://www.chem.uwec.edu/Chem352_S02/pages/manuals/Periodic_Table/Periodic_Table.html",
        "source_name": "元素周期表",
        "attrs": ("記号", "原子番号"),
        "rows": (
            ("水素", {"記号": "H", "原子番号": "1"}),
            ("ヘリウム", {"記号": "He", "原子番号": "2"}),
            ("炭素", {"記号": "C", "原子番号": "6"}),
            ("窒素", {"記号": "N", "原子番号": "7"}),
            ("酸素", {"記号": "O", "原子番号": "8"}),
            ("ナトリウム", {"記号": "Na", "原子番号": "11"}),
            ("鉄", {"記号": "Fe", "原子番号": "26"}),
            ("銅", {"記号": "Cu", "原子番号": "29"}),
            ("銀", {"記号": "Ag", "原子番号": "47"}),
            ("金", {"記号": "Au", "原子番号": "79"}),
            ("鉛", {"記号": "Pb", "原子番号": "82"}),
            ("ウラン", {"記号": "U", "原子番号": "92"}),
        ),
    },
)

# A real procedure with a known order (rice cooking), rendered with
# the steps shuffled and the precedence stated, as native material is.
PROCEDURE_CASES = (
    (("米を研ぐ", "水に浸す", "炊飯器で炊く", "蒸らす", "ほぐす"),
     "炊飯"),
    (("手を洗う", "材料を切る", "鍋を温める", "炒める", "盛り付ける"),
     "調理"),
    (("電源を入れる", "ログインする", "アプリを開く", "作業する",
      "保存する"), "PC作業"),
)


def _ops(ast, programs=None, seen=()):
    found = set()
    if isinstance(ast, dict):
        if isinstance(ast.get("op"), str):
            found.add(ast["op"])
        for arg in ast.get("args", []) or []:
            found |= _ops(arg, programs, seen)
        # A skill that only calls an earlier skill (the generation-4
        # compare skill calls the generation-2 one) has the called
        # skill's shape; resolve through the call.
        if ast.get("op") == "call" and programs:
            key = ast.get("skill")
            if key in programs and key not in seen:
                found |= _ops(programs[key].get("ast"), programs,
                              (*seen, key))
    return found


def skill_kind(skill, programs=None):
    """Which real-data case family a skill belongs to, or None."""
    program = skill.get("executable_representation") or {}
    ops = _ops(program.get("ast"), programs)
    task = str(skill.get("task") or "")
    if "general_missing" in ops and (
            "research_compare" in ops or "call" in ops):
        return "chain_missing_compare"
    if "research_compare_join" in ops:
        return "compare_join"
    if "research_compare" in ops or "research_compare_text" in ops:
        return "compare"
    if "general_missing" in ops:
        return "missing"
    if "general_procedure" in ops:
        return "procedure"
    if "general_contradict" in ops:
        return "contradict"
    if "general_claims" in ops or "general_summarize" in ops:
        return "claims"
    if "research_extract_join" in ops:
        return "extract_join"
    if "research_extract" in ops or "research_extract_text" in ops:
        return "extract"
    if "text_len" in ops and "sum" in ops:
        return "text_lengths"
    if "→" in task and "不足" in task and "一致" in task:
        return "chain_missing_compare"
    return None


_PROSE_PATTERNS = (
    re.compile(r"([^\s、。]+)の([^\s、。]+)は([^\s、。]+)である"),
    re.compile(r"([^\s、。]+)では([^\s、。]+)が([^\s、。]+)です"),
    re.compile(r"([^\s、。]+)の([^\s、。]+)は([^\s、。]+)です"),
    re.compile(r"([^\s、。]+)について、([^\s、。]+)は([^\s、。]+)とされる"),
)


def tabulate_prose(text, tabulator=None):
    """Raw prose -> fact lines the skill can compute over.

    A model callable may be supplied as ``tabulator`` (text -> lines);
    otherwise common Japanese fact phrasings are read deterministically.
    Only lines in the mechanism fact form are returned.
    """
    if tabulator is not None:
        lines = tabulator(text)
        return [str(line).strip() for line in lines if str(line).strip()]
    out = []
    for sentence in str(text).split("。"):
        sentence = sentence.strip()
        if not sentence:
            continue
        for pattern in _PROSE_PATTERNS:
            match = pattern.fullmatch(sentence)
            if match:
                entity, attr, value = match.groups()
                out.append(f"{entity}の{attr}は{value}である。")
                break
    return out


def _sentence(entity, attr, value, variant):
    if variant % 3 == 0:
        return f"{entity}の{attr}は{value}である。"
    if variant % 3 == 1:
        return f"{entity}では{attr}が{value}です。"
    return f"{entity}について、{attr}は{value}とされる。"


def _pick(dataset, offset, count):
    rows = dataset["rows"]
    return [rows[(offset + j) % len(rows)] for j in range(count)]


def _compare_case(dataset, offset):
    # Two documents: fields of two real entities.  A label agrees only
    # when both real values are the same (e.g. same region / currency).
    (name_a, fields_a), (name_b, fields_b) = _pick(dataset, offset, 2)
    attrs = dataset["attrs"]
    docs = [" ".join(f"{attr}={fields[attr]}" for attr in attrs)
            for fields in (fields_a, fields_b)]
    expected = [
        f"{attr}={'一致' if fields_a[attr] == fields_b[attr] else '分岐'}"
        for attr in attrs]
    return {"input": docs, "expected": expected,
            "dataset": dataset["id"], "source_url": dataset["source_url"]}


def _missing_case(dataset, offset):
    rows = _pick(dataset, offset, 3)
    attrs = dataset["attrs"]
    required = list(attrs)
    present = {}
    parts = []
    for index, (entity, fields) in enumerate(rows):
        present[entity] = set()
        for attr in attrs:
            # Each entity omits a different required item in the
            # document; the value itself stays the real table value
            # wherever it is present.
            if index == attrs.index(attr) % 3 and index < len(attrs):
                continue
            present[entity].add(attr)
            parts.append(_sentence(entity, attr, fields[attr],
                                   offset + index))
    prose = "".join(parts)
    doc = f"必要な項目は{'、'.join(required)}である。" + "".join(
        tabulate_prose(prose))
    expected = [f"{entity}に{attr}が無い"
                for entity in sorted(present) for attr in required
                if attr not in present[entity]] or ["不足なし"]
    return {"input": [doc], "expected": expected,
            "dataset": dataset["id"], "source_url": dataset["source_url"]}


def _chain_case(dataset, offset):
    # missing -> compare over real rows: each entity omits one item,
    # so the intermediate missing lines group by entity and the
    # comparison verdict is over which item each entity lacks.
    rows = _pick(dataset, offset, 3)
    attrs = dataset["attrs"]
    required = list(attrs)
    missing_by_entity = {}
    parts = []
    for index, (entity, fields) in enumerate(rows):
        omitted = attrs[index % len(attrs)]
        missing_by_entity[entity] = [omitted]
        for attr in attrs:
            if attr == omitted:
                continue
            parts.append(_sentence(entity, attr, fields[attr],
                                   offset + index))
    doc = f"必要な項目は{'、'.join(required)}である。" + "".join(
        tabulate_prose("".join(parts)))
    # Oracle from the structure: the intermediate missing lines group
    # back into one document per entity, each missing item a field
    # with value 無い.  A label agrees only when every entity lacks
    # that same item; labels appear in missing-line order (entities
    # sorted, then required order).
    labels = []
    for entity in sorted(missing_by_entity):
        for attr in required:
            if attr in missing_by_entity[entity] and attr not in labels:
                labels.append(attr)
    expected = [
        f"{attr}={'一致' if all(attr in missing_by_entity[entity] for entity in missing_by_entity) else '分岐'}"
        for attr in labels]
    return {"input": [doc], "expected": expected,
            "dataset": dataset["id"], "source_url": dataset["source_url"]}


def _claims_case(dataset, offset):
    rows = _pick(dataset, offset, 2)
    attrs = dataset["attrs"]
    parts = []
    expected = []
    for index, (entity, fields) in enumerate(rows):
        for attr in attrs:
            parts.append(_sentence(entity, attr, fields[attr],
                                   offset + index))
            expected.append(f"{entity}の{attr}は{fields[attr]}")
    doc = "".join(tabulate_prose("".join(parts)))
    return {"input": [doc], "expected": sorted(set(expected)),
            "dataset": dataset["id"], "source_url": dataset["source_url"]}


def _extract_case(dataset, offset):
    rows = _pick(dataset, offset, 2)
    attrs = dataset["attrs"]
    docs = [" ".join(f"{attr}={fields[attr]}" for attr in attrs)
            for _entity, fields in rows]
    expected = [f"{index + 1}:{attr}={fields[attr]}"
                for index, (_entity, fields) in enumerate(rows)
                for attr in attrs]
    return {"input": docs, "expected": expected,
            "dataset": dataset["id"], "source_url": dataset["source_url"]}


def _contradict_case(dataset, offset):
    # Two documents about the same real entity; the second carries an
    # older/different real value for one item (another row's value),
    # so exactly that item contradicts.
    (entity, fields), (_other, other_fields) = _pick(dataset, offset, 2)
    attrs = dataset["attrs"]
    conflict_attr = attrs[offset % len(attrs)]
    doc_a = "".join(tabulate_prose("".join(
        _sentence(entity, attr, fields[attr], offset) for attr in attrs)))
    doc_b = "".join(tabulate_prose(_sentence(
        entity, conflict_attr, other_fields[conflict_attr], offset + 1)))
    values = sorted({fields[conflict_attr],
                     other_fields[conflict_attr]})
    expected = ([f"{entity}の{conflict_attr}: {'≠'.join(values)}"]
                if len(values) > 1 else ["矛盾なし"])
    return {"input": [doc_a, doc_b], "expected": expected,
            "dataset": dataset["id"], "source_url": dataset["source_url"]}


def _procedure_case(offset):
    steps, _label = PROCEDURE_CASES[offset % len(PROCEDURE_CASES)]
    shuffled = list(reversed(steps)) if offset % 2 else list(steps)
    text = f"手順は{'、'.join(shuffled)}である。" + "".join(
        f"{steps[j]}は{steps[j + 1]}より前に行う。"
        for j in range(len(steps) - 1))
    return {"input": text, "expected": list(steps),
            "dataset": "procedure", "source_url": None}


def _lengths_case(dataset, offset):
    rows = _pick(dataset, offset, 4)
    names = [entity for entity, _fields in rows]
    return {"input": names,
            "expected": sum(len(name) for name in names),
            "dataset": dataset["id"], "source_url": dataset["source_url"]}


def _joined(builder):
    def build(dataset, offset):
        case = builder(dataset, offset)
        return {**case, "expected": " ".join(case["expected"])}
    return build


_BUILDERS = {
    "compare": _compare_case,
    "compare_join": _joined(_compare_case),
    "extract_join": _joined(_extract_case),
    "missing": _missing_case,
    "chain_missing_compare": _chain_case,
    "claims": _claims_case,
    "extract": _extract_case,
    "contradict": _contradict_case,
    "text_lengths": _lengths_case,
}


def seen_source_urls(store):
    """Source URLs EVA has already seen, for dataset exclusion.

    Dialogue lookup sources live in episode provenance; autonomous
    research sources and observed documents carry their own url.
    This excludes cited/observed pages; a page read but never cited
    may not be recorded, so exclusion is best-effort, not an unseen
    proof (that stays with the symbol test).
    """
    urls = set()
    for table in ("observed_documents", "research_sources"):
        try:
            rows = store.rows(table, 400)
        except Exception:
            continue
        for _key, row in rows:
            if isinstance(row, dict):
                for field in ("url", "source_url", "href"):
                    value = row.get(field)
                    if isinstance(value, str) and value:
                        urls.add(value)
    try:
        episodes = store.rows("episodes", 400)
    except Exception:
        episodes = []
    for _key, row in episodes:
        if not isinstance(row, dict):
            continue
        provenance = row.get("provenance")
        if not isinstance(provenance, dict):
            continue
        for source in provenance.get("dialogue_web_sources") or []:
            if isinstance(source, dict) and source.get("url"):
                urls.add(source["url"])
    return urls


def build_cases(skill, *, seen_urls=(), count=4, programs=None):
    """Real-data cases for one skill; [] when no builder fits."""
    kind = skill_kind(skill, programs)
    if kind is None:
        return kind, []
    if kind == "procedure":
        return kind, [_procedure_case(offset) for offset in range(count)]
    datasets = [dataset for dataset in DATASETS
                if dataset["source_url"] not in set(seen_urls)]
    if not datasets:
        return kind, []
    builder = _BUILDERS[kind]
    cases = []
    for offset in range(count):
        dataset = datasets[offset % len(datasets)]
        cases.append(builder(dataset, offset * 2 + 1))
    return kind, cases


def verify_skill(skill, skills_by_id, *, seen_urls=()):
    """Run one adopted skill over real-data cases.

    Returns a small record: status verified / missed / unmeasured,
    score, case count, datasets used.  Case inputs and expected
    answers stay out of the record (aggregate only), matching the
    baseline/contribution recording rule.
    """
    kind, cases = build_cases(skill, seen_urls=seen_urls,
                              programs=skills_by_id)
    if not cases:
        return {"status": STATUS_UNMEASURED, "kind": kind,
                "cases": 0, "passed": 0, "score": None,
                "reason": "no_real_data_case_builder"
                if kind is None else "all_sources_seen",
                "at": now()}
    program = skill.get("executable_representation") or {}
    passed = 0
    errors = 0
    for case in cases:
        try:
            result, _steps = execute(program, case["input"],
                                     skills_by_id)
        except Exception:
            errors += 1
            continue
        if result == case["expected"]:
            passed += 1
    score = passed / len(cases)
    return {"status": STATUS_VERIFIED if passed == len(cases)
            else STATUS_MISSED,
            "kind": kind, "cases": len(cases), "passed": passed,
            "errors": errors, "score": round(score, 4),
            "datasets": sorted({case["dataset"] for case in cases}),
            "at": now()}


def practical_status(skill):
    record = (skill or {}).get("practical_verification")
    if isinstance(record, dict) and record.get("status") in (
            STATUS_VERIFIED, STATUS_MISSED, STATUS_UNMEASURED):
        return record["status"]
    return STATUS_UNVERIFIED


def _miss_candidate(store, skill, record):
    """Return a practical miss to the learning candidates at once."""
    cluster = f"practical_miss:{skill.get('id')}"
    for _key, row in store.rows("operational", 1000,
                                kind="signal_candidate"):
        if (isinstance(row, dict) and row.get("state") == "pending"
                and row.get("cluster_key") == cluster):
            return None
    candidate_id = "signal-candidate:" + digest(
        ["practical_miss", skill.get("id"), record.get("at")])
    candidate = {
        "id": candidate_id, "kind": "signal_candidate",
        "signal_type": "experience", "cluster_key": cluster,
        "score": 5.0, "threshold": 1.0,
        "evidence": {"count": 1, "kind": "practical_miss",
                     "status": record.get("status"),
                     "skill_id": skill.get("id"),
                     "skill_task": skill.get("task"),
                     "outcome": "missed_on_real_data"},
        "label": (f"実資料で空振りしたスキル: {skill.get('task')}"
                  f"（{record.get('passed')}/{record.get('cases')}）"),
        "experience": {"source": "practical_verification"},
        "state": "pending", "created_at": now(),
    }
    store.put("operational", candidate_id, candidate)
    return candidate_id


def verify_unverified(store, *, limit=None):
    """Verify every inherited skill not yet practically verified.

    Adopted-but-unverified skills (including the ones adopted before
    this gate existed) are confirmed immediately on the next daily
    start; newly adopted skills are picked up by the same sweep.
    Returns {skill_id: record} for the skills checked this time.
    """
    genome = store.genome()
    inherited_ids = list(genome.get("inherited_skill_ids") or [])
    skills = {}
    for skill_id in inherited_ids:
        row = store.get("skills", skill_id)
        if isinstance(row, dict):
            skills[skill_id] = row
    programs = {skill_id: row["executable_representation"]
                for skill_id, row in skills.items()
                if isinstance(row.get("executable_representation"), dict)}
    seen = seen_source_urls(store)
    checked = {}
    for skill_id in inherited_ids:
        skill = skills.get(skill_id)
        if skill is None:
            continue
        if practical_status(skill) not in (STATUS_UNVERIFIED,
                                           STATUS_UNMEASURED):
            continue
        record = verify_skill(skill, programs, seen_urls=seen)
        updated = {**skill, "practical_verification": {
            "status": record["status"], "at": record["at"],
            "score": record.get("score"), "cases": record.get("cases"),
            "passed": record.get("passed"), "kind": record.get("kind"),
            "evidence_ref": f"practical:{skill_id}"}}
        store.put("skills", skill_id, updated)
        store.put("operational", f"practical:{skill_id}", {
            **record, "kind": "practical_verification",
            "case_kind": record.get("kind"), "skill_id": skill_id,
            "skill_task": skill.get("task")})
        if record["status"] == STATUS_MISSED:
            _miss_candidate(store, skill, record)
        checked[skill_id] = record
        if limit is not None and len(checked) >= limit:
            break
    return checked


def practical_counts(store):
    genome = store.genome()
    counts = {STATUS_VERIFIED: 0, STATUS_UNVERIFIED: 0,
              STATUS_MISSED: 0, STATUS_UNMEASURED: 0}
    for skill_id in genome.get("inherited_skill_ids") or []:
        skill = store.get("skills", skill_id)
        if isinstance(skill, dict):
            counts[practical_status(skill)] += 1
    return counts
