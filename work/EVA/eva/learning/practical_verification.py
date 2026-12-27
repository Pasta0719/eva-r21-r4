"""Practical verification of adopted skills on real-data tables.

Adoption proof stays exactly as it was: the unseen synthetic (symbol)
test decides whether a capability is new.  This module adds the second
gate the owner asked for on 2026-12-27: an adopted skill must also
solve cases built from real tabular data (real entity names and real
values) before it may be called 実用確認済み (practically verified).
Both gates passing is what "verified" means here; the symbol proof
alone leaves a skill 採用済み・実用未確認.

Stage order (judge version 2): a skill is read as the ordered
pipeline it actually is.  The AST is walked along its data flow --
``call`` nodes splice the called skill's pipeline in at the position
of the call -- so ``compare -> extract`` and ``contradict -> missing``
keep their order and nesting instead of collapsing into one kind by
priority (version 1 collected the operations as a set; generation 8
``比較→抽出`` was judged as plain ``比較`` and missed 0/4, and
generation 9 ``矛盾→不足`` was judged ``不足→比較`` through part
expansion).  Cases are then built for that exact stage sequence, two
stages or three or any other combination the pipeline states, with
no enumerated list of combinations.

How a case is built, without giving the conclusion away:

* The supply side here is a small set of public real-data tables
  (prefectures, countries, chemical elements) with their source URLs.
  A dataset whose source page EVA has already seen in dialogue
  (observed_documents / research_sources) is excluded.
* The first stage receives its native form rendered from a real
  table (prose fact documents, labelled-field documents, or a native
  text template).  Raw prose is first tabulated into fact lines
  (``tabulate_prose``; a model callable may be passed as the
  tabulator, otherwise a deterministic prose tabulator reads common
  Japanese fact phrasings beyond the three mechanism forms).
* The expected answer is computed by the oracle below from the table
  structure and the meaning of each stage in order -- what a missing
  line, a contradiction line, an extracted field or a verdict line
  carries into the next stage is part of that meaning.  The oracle
  never runs the skill, and never calls the mechanism operations the
  skill is built from, so a pass is not the skill confirming itself.
* A miss is recorded and returned to the learning candidates as a
  pending signal candidate, so "cannot use it on real data" becomes
  the next learning task instead of a silent label.

Discriminative power (judge version 5): cases alternate the
differing side (conflict / omission / 分岐) with the agreeing side
(complete consistent documents, identical labelled documents, no
derivable fact), so a program that always answers the differing
side -- or always the sentinel -- cannot pass.  Labelled material
is rendered not only as ``label=value`` tables but also as the
fact-sentence and colon line forms the research operations read
natively.  Case offsets vary in parity, so verify/procedure cases
are not always the false/reversed side.  World size also rotates
by case (judge version 6): labelled documents vary in document
and label count, causal chains in length, plans in action count
and procedures in step count, so a following table stage --
which counts what the first stage left -- does not answer the
same count on every case merely because the world was always
built the same size (compare/explain/plan/procedure followed by
table were constant for exactly that reason, although other
counts are reachable).  Distinct-answer count alone is not the
ruler (judge version 7): eight cases are built, and the case set
must pass a discrimination audit -- at least two distinct
expected answers, no single answer covering more than three
quarters of the cases, and no trivial strategy (constant answer,
sentinel-only answer, copying the input or its first/last line,
answering empty) passing every case.  The audit numbers
(distinct count, majority share, best trivial score) are recorded
on the judgement, so how much the cases could distinguish is
visible instead of a bare pass.  A case set that fails the audit
cannot distinguish a working skill from a trivial one, so the
skill is ``unmeasured`` (``non_discriminating_cases``), never
verified.

Judgement versioning: every record carries ``JUDGE_VERSION``.  When
the version changes, skills judged under an older version -- missed
ones included, verified ones too, since a wrong case can pass as
easily as fail -- become recheck targets again on the next sweep.
The previous judgement is kept in the record history, never erased.
If a skill previously judged ``missed`` is no longer missed on
recheck, the learning candidates that the misjudgement created are
kept with their history and marked 誤判定により無効 (invalidated by
misjudgement); a still-pending one also leaves the pending state so
it is never chosen.

Honest limits: the tables are real, but the documents are rendered
from them, and real data can never prove the model had not seen it.
That is why proof stays with the symbol test and this gate only
measures practical use.  A skill whose shape this oracle cannot
build cases for -- a branching program, an unknown called skill, a
stage combination whose intermediate form has no defined meaning --
is recorded ``unmeasured``, never ``missed``.
"""
from __future__ import annotations

import re
from collections import deque

from ..dsl import SIGNATURES, execute
from ..kernel import digest, now

STATUS_UNVERIFIED = "unverified"
STATUS_VERIFIED = "verified"
STATUS_MISSED = "missed"
STATUS_UNMEASURED = "unmeasured"

# Version of the judgement method (case construction + oracle).
# 1: operations collected as a set, one kind chosen by priority --
#    stage order and nesting were lost (no version was recorded).
# 2: ordered stage pipeline, cases and oracle follow the sequence.
# 3: derived lines read from both ends (conclusion's 根拠 and
#    premise's 帰結, matching the mechanism), and compare/extract
#    of an empty table answer a sentinel line instead of [].
# 4: the open-learning acts (table / state_action / dialogue /
#    procedure_record / record) are measurable stages with native
#    real-data worlds and intermediate-line meanings, instead of
#    unsupported_shape forever; bare-token answer lines (selected
#    entities, plan/procedure steps, the chosen案, a predicted
#    value, a causal chain) carry the same facts into a following
#    stage that the mechanism reads from them.
# 5: agreeing/negative side alternates with the differing side,
#    labelled material also in fact-sentence / colon line forms,
#    offset parity varies, and constant expected answers are
#    unmeasured instead of a pass a constant program could earn.
# 6: world size rotates by case (labelled document/label counts,
#    causal chain length, plan action count, procedure step
#    count); at a fixed size, compare / compare_text / explain /
#    plan / procedure followed by table answered one constant
#    count and stayed unmeasured although other answers are
#    reachable.  The constant-answer gate itself is unchanged.
# 7: eight cases instead of four, and discriminative power is
#    audited beyond distinct-answer count: majority share at
#    most 3/4, and no trivial strategy (constant / sentinel /
#    copy-input / empty) passes every case.  The audit numbers
#    are recorded on the judgement.
# Bump whenever case construction or the oracle changes meaningfully;
# records judged under an older version are rechecked, and learning
# candidates created by a judgement that no longer stands are marked
# invalidated instead of deleted.
JUDGE_VERSION = 7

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


# ---------------------------------------------------------------------
# Stage extraction: the ordered pipeline a skill actually performs.
#
# A stage is (act, variant): act names mirror the document acts of
# criterion_general (claims / summarize / infer / explain / verify /
# contradict / missing / plan / procedure / predict / select /
# choose / translate / compare / extract); variant is "texts"
# (texts -> texts), "text" (text -> texts, or text -> text for
# translate), "join" (texts -> text, the *_join research ops) or
# "text_join" (text -> text, the *_text_join research ops).
# Simple one-argument wrappers (strip, split, sort_texts, ...) are
# adapters: they transform the value between stages and the oracle
# applies the same transform.  Anything branching (if / map / fold /
# concat / append_*) is not a stage pipeline; such a shape is
# unmeasured, not missed.
# Research stages are derived from the DSL signature table itself
# (act from the op name, variant from its input/output types), so
# every compare/extract form the DSL can express -- all 2 acts x 4
# type pairs -- is measurable here; a hand-listed table missing
# text>text left such skills unmeasured forever.
_RESEARCH_VARIANTS = {("texts", "texts"): "texts",
                      ("text", "texts"): "text",
                      ("texts", "text"): "join",
                      ("text", "text"): "text_join"}
_STAGE_OPS = {
    **{op: (op.split("_")[1], _RESEARCH_VARIANTS[(params[0], output)])
       for op, (params, output) in SIGNATURES.items()
       if op.startswith(("research_compare", "research_extract"))
       and len(params) == 1
       and (params[0], output) in _RESEARCH_VARIANTS},
    **{f"general_{act}": (act, "texts") for act in (
        "claims", "summarize", "infer", "contradict", "missing",
        "select", "table", "state_action", "dialogue",
        "procedure_record", "record")},
    **{f"general_{act}": (act, "text") for act in (
        "explain", "verify", "plan", "procedure", "predict",
        "choose", "translate")},
}

# adapter op -> (input_type, output_type)
_ADAPTER_OPS = {
    "strip": ("text", "text"),
    "lower": ("text", "text"),
    "upper": ("text", "text"),
    "reverse_text": ("text", "text"),
    "split": ("text", "texts"),
    "sort_texts": ("texts", "texts"),
    "reverse_texts": ("texts", "texts"),
    "first_text": ("texts", "text"),
    "last_text": ("texts", "text"),
    "list_len": ("texts", "num"),
}

# Adapters allowed before the first stage: reordering the input
# documents, or stripping a text input, keeps the native form the
# first stage is fed.  Any other pre-stage transform changes the
# native form in a way this oracle does not model -> unmeasured.
_PRE_STAGE_ADAPTERS = {"sort_texts", "reverse_texts", "strip"}


def _stage_input_type(act, variant):
    return "text" if variant in ("text", "text_join") else "texts"


def _stage_output_type(act, variant):
    if variant in ("join", "text_join") or act == "translate":
        return "text"
    return "texts"


def _stage_label(act, variant):
    if act in ("compare", "extract") and variant in (
            "join", "text", "text_join"):
        return f"{act}_{variant}"
    return act


def _pipeline(ast, programs, seen=(), depth=0):
    """(items, base) for a pipeline AST, or (None, reason).

    Items are in execution order: ("stage", act, variant) and
    ("adapter", op).  ``call`` splices the called skill's items in
    at the call position, after whatever produced its argument, so
    nesting and order survive expansion.  ``base`` is "input" or
    "const" (a skill that ignores its input still has stages; the
    cases then simply will not match its constant answer).
    """
    if not isinstance(ast, dict) or depth > 64:
        return None, "unsupported_shape"
    op = ast.get("op")
    args = ast.get("args") or []
    if op in ("input", "const"):
        return ([], op) if not args else (None, "unsupported_shape")
    if op == "call":
        if len(args) != 1:
            return None, "unsupported_shape"
        key = ast.get("skill")
        if key in seen:
            return None, "unsupported_shape"
        if not programs or key not in programs:
            return None, "unknown_call"
        head, base = _pipeline(args[0], programs, seen, depth + 1)
        if head is None:
            return None, base
        sub, sub_base = _pipeline(
            (programs[key] or {}).get("ast"), programs,
            (*seen, key), depth + 1)
        if sub is None:
            return None, sub_base
        if sub_base == "const" and head:
            # The called skill ignores its argument, so the head
            # pipeline's output never reaches its stages; the
            # spliced order would not be the real data flow.
            return None, "unsupported_shape"
        return head + sub, base
    if op in _STAGE_OPS or op in _ADAPTER_OPS:
        if len(args) != 1:
            return None, "unsupported_shape"
        head, base = _pipeline(args[0], programs, seen, depth + 1)
        if head is None:
            return None, base
        item = (("stage",) + _STAGE_OPS[op] if op in _STAGE_OPS
                else ("adapter", op))
        return head + [item], base
    return None, "unsupported_shape"


def _is_text_lengths(ast, programs, seen=()):
    """sum(map(input, text_len(item))), possibly call-wrapped."""
    if not isinstance(ast, dict):
        return False
    if ast.get("op") == "call":
        args = ast.get("args") or []
        key = ast.get("skill")
        if (len(args) == 1 and args[0].get("op") == "input"
                and programs and key in programs and key not in seen):
            return _is_text_lengths(
                (programs[key] or {}).get("ast"), programs,
                (*seen, key))
        return False
    args = ast.get("args") or []
    if ast.get("op") != "sum" or len(args) != 1:
        return False
    mapped = args[0]
    if not isinstance(mapped, dict) or mapped.get("op") != "map":
        return False
    map_args = mapped.get("args") or []
    if len(map_args) != 2 or map_args[0].get("op") != "input":
        return False
    inner = map_args[1]
    if not isinstance(inner, dict) or inner.get("op") != "text_len":
        return False
    inner_args = inner.get("args") or []
    return len(inner_args) == 1 and inner_args[0].get("op") == "item"


def _skill_plan(skill, programs=None):
    """Ordered stage plan for one skill, or why there is none.

    Returns {kind, stages, items, base} for a measurable pipeline
    (kind is the stage sequence, e.g. "contradict+missing"), or
    {kind: None, stages: [], reason} for a shape with no real-data
    case builder.  The type flow through the pipeline must line up
    with the program's declared input/output types; a mismatch is a
    shape this oracle cannot feed, hence unmeasured, not missed.
    """
    program = (skill or {}).get("executable_representation") or {}
    ast = program.get("ast")
    if _is_text_lengths(ast, programs):
        if (program.get("input_type"), program.get("output_type")) \
                != ("texts", "num"):
            return {"kind": None, "stages": [],
                    "reason": "unsupported_shape"}
        return {"kind": "text_lengths", "stages": ["text_lengths"],
                "items": [], "base": "input"}
    items, base = _pipeline(ast, programs)
    if items is None:
        return {"kind": None, "stages": [], "reason": base}
    stages = [(item[1], item[2]) for item in items
              if item[0] == "stage"]
    if not stages:
        return {"kind": None, "stages": [],
                "reason": "unsupported_shape"}
    # Type flow: pre-stage adapters, then stages/adapters in order.
    current = _stage_input_type(*stages[0])
    seen_stage = False
    for item in items:
        if item[0] == "stage":
            _tag, act, variant = item
            if _stage_input_type(act, variant) != current:
                return {"kind": None, "stages": [],
                        "reason": "unsupported_shape"}
            current = _stage_output_type(act, variant)
            seen_stage = True
        else:
            _tag, op = item
            if not seen_stage and op not in _PRE_STAGE_ADAPTERS:
                return {"kind": None, "stages": [],
                        "reason": "unsupported_shape"}
            source, target = _ADAPTER_OPS[op]
            if source != current:
                return {"kind": None, "stages": [],
                        "reason": "unsupported_shape"}
            current = target
    if base == "input" and program.get("input_type") not in (
            None, _stage_input_type(*stages[0])):
        return {"kind": None, "stages": [],
                "reason": "unsupported_shape"}
    if program.get("output_type") not in (None, current):
        return {"kind": None, "stages": [],
                "reason": "unsupported_shape"}
    return {"kind": "+".join(_stage_label(act, variant)
                             for act, variant in stages),
            "stages": [act for act, _variant in stages],
            "items": items, "base": base}


def skill_kind(skill, programs=None):
    """Stage-sequence kind of a skill (e.g. "compare+extract").

    None when no real-data case builder fits the shape.  Order is
    the pipeline order; this is never collapsed to a single stage.
    """
    return _skill_plan(skill, programs)["kind"]


def skill_stages(skill, programs=None):
    """Ordered act list a skill performs, [] when unmeasurable."""
    return _skill_plan(skill, programs)["stages"]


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



# ---------------------------------------------------------------------
# Initial real-data worlds, one native form per first stage.
#
# The oracle state is structured (fact documents / labelled
# documents / native text), never the rendered string, so the
# expected answer is computed from the table structure.  Rendering
# turns the state into the document(s) the skill receives.
class _Unsupported(Exception):
    """The oracle cannot model this shape; record unmeasured."""


def _conflict_value(dataset, attr, current, offset):
    """A different real value for attr, from another row."""
    rows = dataset["rows"]
    for j in range(len(rows)):
        value = rows[(offset + j) % len(rows)][1][attr]
        if value != current:
            return value
    raise _Unsupported("no_conflict_value")


def _fact_world(dataset, offset, agree=False,
                extra_required=False):
    """Prose fact documents with omissions and one conflict.

    Three real entities, two attributes.  Each entity omits a
    different cell (rotating), a second document carries
    conflicting real values for two cells (different entities and
    attributes, so a following missing/compare stage still has
    varying work instead of a constant sentinel), and the head
    document
    states the required items and the selection condition/order --
    rich enough that claims, summarize, contradict, missing and
    select each have something to bite on, in any order after them.
    """
    (name_a, fields_a), (name_b, fields_b), (name_c, fields_c) = \
        _pick(dataset, offset, 3)
    attr_x, attr_y = dataset["attrs"]
    pattern = offset % 3
    if pattern == 0:
        doc1 = [(name_a, attr_x, fields_a[attr_x]),
                (name_a, attr_y, fields_a[attr_y]),
                (name_b, attr_x, fields_b[attr_x]),
                (name_c, attr_y, fields_c[attr_y])]
        conflicts = [(name_a, attr_x, _conflict_value(
            dataset, attr_x, fields_a[attr_x], offset + 3)),
            (name_c, attr_y, _conflict_value(
                dataset, attr_y, fields_c[attr_y], offset + 4))]
    elif pattern == 1:
        doc1 = [(name_a, attr_x, fields_a[attr_x]),
                (name_a, attr_y, fields_a[attr_y]),
                (name_b, attr_y, fields_b[attr_y]),
                (name_c, attr_x, fields_c[attr_x])]
        conflicts = [(name_b, attr_y, _conflict_value(
            dataset, attr_y, fields_b[attr_y], offset + 3)),
            (name_c, attr_x, _conflict_value(
                dataset, attr_x, fields_c[attr_x], offset + 4))]
    else:
        doc1 = [(name_a, attr_x, fields_a[attr_x]),
                (name_b, attr_x, fields_b[attr_x]),
                (name_b, attr_y, fields_b[attr_y]),
                (name_c, attr_y, fields_c[attr_y])]
        conflicts = [(name_c, attr_y, _conflict_value(
            dataset, attr_y, fields_c[attr_y], offset + 3)),
            (name_a, attr_x, _conflict_value(
                dataset, attr_x, fields_a[attr_x], offset + 4))]
    if agree:
        # Agreeing side: complete documents, the second document
        # repeats facts exactly (no conflict, nothing missing),
        # and the selection condition matches nobody.  A program
        # that always reports a contradiction / a missing item /
        # a selected entity fails here.
        rows = [(name_a, fields_a), (name_b, fields_b),
                (name_c, fields_c)]
        doc1 = [(name, attr, fields[attr]) for name, fields in rows
                for attr in (attr_x, attr_y)]
        doc2 = [(name_a, attr_x, fields_a[attr_x]),
                (name_b, attr_y, fields_b[attr_y])]
        present = {fields[attr_x] for _name, fields in rows}
        absent = next((fields[attr_x] for _name, fields
                       in dataset["rows"]
                       if fields[attr_x] not in present),
                      fields_a[attr_x])
        return {"form": "facts", "docs": [doc1, doc2],
                "required": [attr_x, attr_y]
                + (["備考"] if extra_required else []),
                "condition": (attr_x, absent),
                "order_attr": attr_y}
    return {"form": "facts", "docs": [doc1, conflicts],
            "required": [attr_x, attr_y]
            + (["備考"] if extra_required else []),
            "condition": (attr_x, fields_a[attr_x]),
            "order_attr": attr_y}


def _labelled_world(dataset, offset, agree=False, case_index=0):
    """Labelled-field documents; document/label counts rotate.

    Sizes cycle (documents, labels) = (3, 2), (3, 1), (2, 2),
    (4, 1), so a following stage that counts verdicts or
    extracted fields (table after compare) answers a different
    count per case instead of the one constant count a fixed
    3-document/2-label world always produced.  The differing
    side omits one field from one document when there are two
    labels to omit from; a one-label world differs by its values
    (distinct per row for the first attribute).  No document is
    ever empty, so the sentence and colon renderings keep the
    same document count the oracle judges.
    """
    doc_count, label_count = ((3, 2), (3, 1), (2, 2), (4, 1))[
        case_index % 4]
    rows = _pick(dataset, offset, doc_count)
    labels = dataset["attrs"][:label_count]
    if agree:
        # Agreeing side: every document carries the same fields
        # with the same real values, so compare must answer 一致
        # for every label -- the side the differing cases never
        # produce (omitted fields and differing values made every
        # verdict 分岐).
        fields = rows[0][1]
        docs = [[(attr, fields[attr]) for attr in labels]
                for _row in rows]
        return {"form": "labelled", "docs": docs}
    docs = []
    for index, (_entity, fields) in enumerate(rows):
        doc = [(attr, fields[attr]) for attr in labels]
        if label_count > 1 and index == offset % doc_count:
            omit = labels[(offset // doc_count) % label_count]
            doc = [field for field in doc if field[0] != omit]
        docs.append(doc)
    return {"form": "labelled", "docs": docs}


def _text_world(act, dataset, offset, case_index=0):
    """Native text template for a text-input first stage.

    World size rotates by case for the acts whose answer a
    following table stage counts: causal chain length
    (explain), action count (plan) and step count (procedure).
    At the old fixed sizes those chains answered one constant
    count and stayed unmeasured although other counts are
    reachable.
    """
    (name_a, fields_a), (name_b, fields_b), (name_c, fields_c) = \
        _pick(dataset, offset, 3)
    attr_x, attr_y = dataset["attrs"]
    if act == "procedure":
        steps, _label = PROCEDURE_CASES[offset % len(PROCEDURE_CASES)]
        # A prefix of the real procedure: 5, 3, 4, then 2 steps.
        steps = steps[: (5, 3, 4, 2)[case_index % 4]]
        shuffled = list(reversed(steps)) if offset % 2 else list(steps)
        text = f"手順は{'、'.join(shuffled)}である。" + "".join(
            f"{steps[j]}は{steps[j + 1]}より前に行う。"
            for j in range(len(steps) - 1))
    elif act == "explain":
        # Causal chain of 3, 2, 4, then 5 real entities.
        names = [entity for entity, _fields in _pick(
            dataset, offset, (3, 2, 4, 5)[case_index % 4])]
        text = "".join(f"{cause}が起きると{effect}が起きる。"
                       for cause, effect in zip(names, names[1:]))
        text += f"質問は{names[-1]}の原因である。"
    elif act == "verify":
        claim = fields_a[attr_x] if offset % 2 == 0 else _conflict_value(
            dataset, attr_x, fields_a[attr_x], offset + 3)
        text = (f"{name_a}の{attr_x}は{fields_a[attr_x]}である。"
                f"{name_a}の{attr_y}は{fields_a[attr_y]}である。"
                f"主張は{name_a}の{attr_x}が{claim}であること。")
    elif act == "plan":
        # Plan of 2, 1, 3, then 4 actions between real entities;
        # action names stay distinct when the plan grows past the
        # two attribute names.
        action_count = (2, 1, 3, 4)[case_index % 4]
        states = [entity for entity, _fields in _pick(
            dataset, offset, action_count + 1)]
        names = []
        for index in range(action_count):
            base = attr_x if index % 2 == 0 else attr_y
            names.append(base if index < 2
                         else f"{base}{index // 2 + 1}")
        text = (f"現在は{states[0]}である。"
                f"目標は{states[-1]}である。")
        text += "".join(
            f"行動{name}は{pre}のときに{eff}にする。"
            for name, pre, eff in zip(names, states, states[1:]))
    elif act == "predict":
        # Atomic numbers are the real numeric column; the rule adds
        # another real atomic number to the last history value.
        numbers = [int(fields[attr_y]) for _name, fields in
                   _pick(dataset, offset, 3)]
        step = int(_pick(dataset, offset + 3, 1)[0][1][attr_y])
        text = (f"履歴は{'、'.join(str(n) for n in numbers)}である。"
                f"規則は前の値に{step}を加えることである。")
    elif act == "choose":
        rows = _pick(dataset, offset, 3)
        costs = [int(fields[attr_y]) for _name, fields in rows]
        limit = sorted(costs)[1]
        text = f"制約は費用が{limit}以下であること。" + "".join(
            f"案{name}の費用は{int(fields[attr_y])}、"
            f"効果は{100 - int(fields[attr_y])}である。"
            for name, fields in rows)
    elif act == "translate":
        text = (f"用語対応は{name_a}が{fields_a[attr_x]}、"
                f"{name_b}が{fields_b[attr_x]}である。"
                f"文は{name_a} {name_b}である。")
    else:  # pragma: no cover - guarded by stage table
        raise _Unsupported(act)
    return {"form": "text", "text": text}


# Native worlds for the open-learning acts.  Tokens are real table
# entities/values; the structure each act judges (grouping, state
# transitions and costs, cue->intent codebook, procedure record,
# record order) is stated in the documents, as the plan/choose/
# translate templates already state theirs.  Four structural shapes
# per act rotate by case index: a group with no quantity, a
# goal-reaching action that is not the cheapest, tied intent votes,
# an unknown cue, a skipped/inverted procedure step, a record whose
# latest entry is not the last document, and the sentinel shape
# where the act reports nothing.
def _table_world(dataset, offset, shape):
    attr_x, attr_y = dataset["attrs"]
    entries = []
    for entity, fields in _pick(dataset, offset, 6):
        if dataset["id"] == "elements":
            category, quantity = "元素", int(fields[attr_y])
        else:
            category = fields[attr_y]
            quantity = len(fields[attr_x])
        entries.append([entity, category, quantity])
    if shape == 1:
        entries[-1][2] = None       # a row with no quantity
        entries[-2][1] = None       # a row with no category: skipped
    elif shape == 2:
        first = entries[0][1]
        for entry in entries:
            if entry[1] == first:
                entry[2] = None     # a whole group with no quantity
    elif shape == 3:
        entries = entries[:3]
    docs = []
    for chunk in (entries[:3], entries[3:]):
        if not chunk:
            continue
        parts = ["集計は分類ごとの件数と数量の合計である。"] \
            if not docs else []
        for entity, category, quantity in chunk:
            if category is not None:
                parts.append(f"{entity}の分類は{category}である。")
            if quantity is not None:
                parts.append(f"{entity}の数量は{quantity}である。")
        docs.append("".join(parts))
    return {"form": "table",
            "entries": [tuple(entry) for entry in entries],
            "docs": docs}


def _state_action_world(dataset, offset, shape):
    rows = _pick(dataset, offset, 4)
    names = [entity for entity, _fields in rows]
    attr_x = dataset["attrs"][0]
    acts = [fields[attr_x] for _entity, fields in rows]
    a, b, c, d = names
    if shape == 0:
        # Reaching the goal wins over being cheapest.
        actions = [(acts[0], a, b, 9), (acts[1], a, c, 1),
                   (acts[2], b, d, 1)]
        current, goal = a, b
    elif shape == 1:
        actions = [(acts[0], a, b, 5)]
        current, goal = a, b
    elif shape == 2:
        # No candidate reaches the goal; cheapest wins, ties to
        # the smallest action name.  The third action is not
        # available from the current state but is still judged.
        actions = [(acts[0], a, b, 4), (acts[1], a, c, 4),
                   (acts[2], b, d, 1)]
        current, goal = a, d
    else:
        actions = [(acts[0], b, c, 3), (acts[1], c, d, 3)]
        current, goal = a, d     # nothing to do from here
    parts = [f"現在は{current}である。", f"目標は{goal}である。"]
    for name, pre, eff, cost in actions:
        parts.append(f"行動{name}は{pre}のときに{eff}にする。")
        parts.append(f"{name}の費用は{cost}である。")
    return {"form": "state_action", "current": current,
            "goal": goal, "actions": actions,
            "docs": ["".join(parts)]}


def _dialogue_world(dataset, offset, shape):
    rows = _pick(dataset, offset, 8)
    attr_x, attr_y = dataset["attrs"]
    utterances = [entity for entity, _fields in rows[:3]]
    cues = [fields[attr_x] for _entity, fields in rows[3:8]]
    intents = []
    for _entity, fields in dataset["rows"]:
        if fields[attr_y] not in intents:
            intents.append(fields[attr_y])
    intent_a, intent_b = intents[0], intents[1]
    a, b, c = utterances
    if shape == 0:
        heard = [(a, cues[:3]), (b, cues[3:4])]
        mapping = [(cues[0], intent_a), (cues[1], intent_a),
                   (cues[2], intent_b), (cues[3], intent_b)]
    elif shape == 1:
        heard = [(a, cues[:2]), (b, cues[:2])]
        mapping = [(cues[0], intent_a), (cues[1], intent_b)]
    elif shape == 2:
        heard = [(a, cues[4:5]), (b, cues[1:2])]
        mapping = [(cues[0], intent_a), (cues[1], intent_b)]
    else:
        heard = [(a, cues[:1]), (b, cues[1:2]), (c, cues[2:4])]
        mapping = [(cues[0], intent_a), (cues[1], intent_a),
                   (cues[2], intent_b), (cues[3], intent_b)]
    cue_doc = "".join(f"{utt}の手がかりは{cue}である。"
                      for utt, heard_cues in heard
                      for cue in heard_cues)
    map_doc = "".join(f"{cue}の意図は{intent}である。"
                      for cue, intent in mapping)
    return {"form": "dialogue", "heard": heard,
            "mapping": mapping, "docs": [cue_doc, map_doc]}


def _procedure_record_world(offset, shape):
    steps, _label = PROCEDURE_CASES[offset % len(PROCEDURE_CASES)]
    if shape == 0:
        stamps = {step: (index + 1) * 10
                  for index, step in enumerate(steps)}
    elif shape == 1:
        stamps = {step: (index + 1) * 10
                  for index, step in enumerate(steps) if index != 2}
    elif shape == 2:
        stamps = {step: (index + 1) * 10
                  for index, step in enumerate(steps)}
        stamps[steps[0]], stamps[steps[1]] = 30, 20
    else:
        stamps = {}
    parts = [f"手順は{'、'.join(steps)}である。"]
    for step in steps:
        if step in stamps:
            parts.append(f"{step}の記録は完了である。")
            parts.append(f"{step}の時刻は{stamps[step]}である。")
    return {"form": "procedure_record", "steps": list(steps),
            "recorded": {step: "完了" for step in stamps},
            "stamps": stamps, "docs": ["".join(parts)]}


def _record_world(dataset, offset, shape):
    (name_a, fields_a), (name_b, fields_b) = _pick(dataset, offset, 2)
    attr_x, attr_y = dataset["attrs"]
    updated = _conflict_value(dataset, attr_x, fields_a[attr_x],
                              offset + 3)
    if shape == 0:
        entries = [(2, [(name_a, attr_x, updated)]),
                   (1, [(name_a, attr_x, fields_a[attr_x]),
                        (name_a, attr_y, fields_a[attr_y])]),
                   (3, [(name_b, attr_x, fields_b[attr_x])])]
    elif shape == 1:
        entries = [(1, [(name_a, attr_x, fields_a[attr_x]),
                        (name_b, attr_x, fields_b[attr_x])]),
                   (2, [(name_a, attr_x, fields_a[attr_x]),
                        (name_b, attr_y, fields_b[attr_y])])]
    elif shape == 2:
        entries = [(1, [(name_a, attr_x, fields_a[attr_x])]),
                   (2, [(name_a, attr_y, fields_a[attr_y])]),
                   (3, [(name_a, attr_x, updated),
                        (name_b, attr_x, fields_b[attr_x])])]
    else:
        entries = [(1, [(name_a, attr_x, fields_a[attr_x]),
                        (name_a, attr_y, fields_a[attr_y])]),
                   (1, [(name_a, attr_x, updated)])]
    docs = [f"記録順は{seq}である。" + "".join(
                f"{entity}の{attr}は{value}である。"
                for entity, attr, value in facts)
            for seq, facts in entries]
    return {"form": "record", "entries": entries, "docs": docs}


def _initial_state(act, variant, dataset, offset, case_index=0,
                   extra_required=False):
    # Alternate sides: odd cases are the agreeing/negative side
    # for the acts whose differing side was previously the only
    # one built.  Other acts already rotate shapes/parity.
    agree = case_index % 2 == 1
    if act in ("claims", "summarize", "contradict", "missing",
               "select"):
        return _fact_world(dataset, offset, agree=agree,
                           extra_required=extra_required)
    if act == "infer":
        (name_a, _fa), (name_b, _fb), (name_c, _fc) = \
            _pick(dataset, offset, 3)
        # Agreeing side: only the conclusion is known, so nothing
        # is derivable (導ける事実なし).
        return {"form": "infer",
                "known": [name_c] if agree else [name_a],
                "rules": [(name_a, name_b), (name_b, name_c)]}
    if act in ("compare", "extract"):
        return _labelled_world(dataset, offset, agree=agree,
                               case_index=case_index)
    shape = case_index % 4
    if act == "table":
        return _table_world(dataset, offset, shape)
    if act == "state_action":
        return _state_action_world(dataset, offset, shape)
    if act == "dialogue":
        return _dialogue_world(dataset, offset, shape)
    if act == "procedure_record":
        return _procedure_record_world(offset, shape)
    if act == "record":
        return _record_world(dataset, offset, shape)
    return _text_world(act, dataset, offset, case_index=case_index)


def _render_input(state, act, variant, offset, form="table"):
    """Structured initial state -> the value the skill receives."""
    state_form = state["form"]
    if state_form == "facts":
        docs = []
        for index, facts in enumerate(state["docs"]):
            prose = "".join(
                _sentence(entity, attr, value, offset + index)
                for entity, attr, value in facts)
            doc = "".join(tabulate_prose(prose))
            if index == 0:
                required, condition = state["required"], \
                    state["condition"]
                head = (f"必要な項目は{'、'.join(required)}である。"
                        f"条件は{condition[0]}が{condition[1]}であること。"
                        f"並び順は{state['order_attr']}の小さい順。")
                doc = head + doc
            docs.append(doc)
        return docs
    if state_form == "labelled":
        if variant in ("text", "text_join"):
            docs = [" ".join(f"{label}={value}"
                             for label, value in fields)
                    for fields in state["docs"]]
            return " | ".join(docs)
        if form == "sentence":
            # Fact-sentence lines, grouped by 資料N entity when
            # read back: the same documents, not a table.
            return [f"資料{index + 1}の{label}は{value}"
                    for index, fields in enumerate(state["docs"])
                    for label, value in fields]
        if form == "colon":
            return [f"資料{index + 1}の{label}: {value}"
                    for index, fields in enumerate(state["docs"])
                    for label, value in fields]
        return [" ".join(f"{label}={value}" for label, value in fields)
                for fields in state["docs"]]
    if state_form == "infer":
        text = "".join(f"{fact}である。" for fact in state["known"])
        text += "".join(f"{premise}ならば{conclusion}である。"
                        for premise, conclusion in state["rules"])
        return [text]
    if state_form in ("table", "state_action", "dialogue",
                "procedure_record", "record"):
        return list(state["docs"])
    return state["text"]


def _apply_pre_stage_adapters(items, state, rendered):
    """Reorder input documents / strip text before the first stage.

    The permutation is taken from the rendered input the skill
    receives; only the structured state is permuted (the skill
    itself applies the adapter to the input), so oracle and skill
    see the same document order after the adapter.
    """
    for item in items:
        if item[0] == "stage":
            break
        op = item[1]
        if op == "strip" and state["form"] == "text" and \
                isinstance(rendered, str):
            state = {**state, "text": state["text"].strip()}
        elif op in ("sort_texts", "reverse_texts") and \
                isinstance(rendered, list) and (
                    state["form"] in ("facts", "labelled", "infer")
                    or isinstance(state.get("docs"), list)):
            if op == "sort_texts":
                order = sorted(range(len(rendered)),
                               key=lambda i: rendered[i])
            else:
                order = list(reversed(range(len(rendered))))
            if isinstance(state.get("docs"), list):
                state = {**state,
                         "docs": [state["docs"][i] for i in order]}
                if state["form"] == "record":
                    # Record entries are aligned with their
                    # documents; the tie-break is document order.
                    state = {**state, "entries": [
                        state["entries"][i] for i in order]}
        else:
            raise _Unsupported(op)
    return state, rendered



# ---------------------------------------------------------------------
# Oracle: stage meanings over structured states.
#
# After the first stage the value is answer lines.  Each line keeps
# a semantic tag -- what it carries into a next stage -- because the
# next stage's meaning is defined over those lines: a missing line
# says an entity lacks an item, a contradiction line carries both
# conflicting values, an extracted field names its document, a
# verdict line carries the judgement, and so on.  The oracle derives
# the next stage's facts/documents from the tags, from the table
# structure and stage meanings alone; it never runs the skill or
# the mechanism operations.
#
# Line tags: ("claim", entity, attr, value), ("fact", entity, attr,
# value), ("missing", entity, attr), ("contradiction", entity,
# attr, values), ("extract", doc_no, label, value), ("verdict",
# label, result), ("derived", fact, premise), ("plain",).
_SENTINELS = ("矛盾なし", "不足なし", "該当なし", "条件が無い",
              "導ける事実なし", "手順が無い", "順序を決められない",
              "質問が無い", "原因が無い", "主張が無い", "根拠が無い",
              "根拠なし", "現在か目標が無い", "到達できない",
              "規則が無い", "制約が無い", "条件を満たす案が無い",
              "文が無い", "既に目標", "支持される", "反する",
              "事実なし", "判定なし", "抽出なし",
              "集計なし", "行動なし", "意図なし", "記録なし",
              "履歴が無い")


def _lines(pairs):
    # A line's meaning for the next stage is its form, not the
    # intent it was built with: a verdict over a label like
    # "1:地方" reads back as an extracted field, exactly as the
    # next stage would read it.  Tags are therefore re-derived
    # from the line text (see _tag_line).
    return {"form": "lines",
            "lines": [(text, _tag_line(text)) for text, _tag in pairs]}


def _plain_lines(texts):
    return _lines([(text, ("plain",)) for text in texts])


def _state_facts(state):
    """(facts, question) for a fact act: [(doc, entity, attr, value)].

    Question metadata (required items / selection condition) exists
    only in the native first-stage form; intermediate lines dropped
    it, so later stages derive their question from the table the
    lines carry -- that is part of those stages' meaning.
    """
    if state["form"] == "facts":
        facts = [(index, entity, attr, value)
                 for index, doc in enumerate(state["docs"])
                 for entity, attr, value in doc]
        return facts, state
    if state["form"] != "lines":
        raise _Unsupported(state["form"])
    facts = []
    for index, (text, tag) in enumerate(state["lines"]):
        kind = tag[0]
        if kind == "plain":
            # Bare answer lines carry facts too, exactly as the
            # mechanism reads them back: a selected entity / plan
            # or procedure step / chosen案 is listed at a position,
            # a predicted value stands alone, an explanation is a
            # causal chain, and a choice verdict carries its
            # cost/effect.  Sentinel lines carry nothing.
            if text in _SENTINELS:
                continue
            match = re.fullmatch(
                r"費用(-?\d+(?:\.\d+)?)、効果(-?\d+(?:\.\d+)?)", text)
            if match:
                facts.append((index, "選定案", "費用", match.group(1)))
                facts.append((index, "選定案", "効果", match.group(2)))
            elif "→" in text and not re.search(r"[\s、。]", text):
                parts = [part for part in text.split("→") if part]
                if len(parts) >= 2:
                    facts.extend(
                        (index, effect, "原因", cause)
                        for cause, effect in zip(parts, parts[1:]))
                    facts.append((index, parts[-1], "根源", parts[0]))
                    facts.append((index, parts[0], "根源", parts[0]))
            elif re.fullmatch(r"-?\d+(?:\.\d+)?", text):
                facts.append((index, "予測", "値", text))
            elif re.fullmatch(r"[^\s、。：:=|]+", text):
                name = text[1:] if text.startswith("案") \
                    and len(text) > 1 else text
                facts.append((index, name, "順序", str(index + 1)))
                facts.append((index, name, "該当", "有"))
        elif kind in ("claim", "fact"):
            facts.append((index, tag[1], tag[2], tag[3]))
        elif kind == "missing":
            facts.append((index, tag[1], "不足", tag[2]))
        elif kind == "contradiction":
            facts.extend((index, tag[1], tag[2], value)
                         for value in tag[3])
        elif kind == "extract":
            facts.append((index, tag[2], "値", tag[3]))
            facts.append((index, tag[2], f"資料{tag[1]}", tag[3]))
        elif kind == "verdict":
            facts.append((index, tag[1], "判定", tag[2]))
        elif kind == "derived":
            # Derived line from both ends, as the mechanism
            # reads it: conclusion's 根拠, premise's 帰結.
            facts.append((index, tag[1], "根拠", tag[2]))
            facts.append((index, tag[2], "帰結", tag[1]))
    return facts, None


def _state_labelled(state):
    """Labelled documents for compare/extract.

    Intermediate lines group back into documents (extracted fields
    by document number, missing/fact/contradiction/derived lines by
    entity); when any such line is present, lines of other forms
    contribute no document.  With no intermediate line at all, each
    line is its own labelled document (a verdict line is one field).
    """
    if state["form"] == "labelled":
        return state["docs"]
    if state["form"] == "text":
        # A text input joins documents with " | "; each part is
        # read as one line form (a lone extracted field groups by
        # its document number) or, failing that, as labelled tokens.
        pairs = [(doc.strip(), _tag_line(doc.strip()))
                 for doc in state["text"].split(" | ")]
    elif state["form"] == "lines":
        pairs = state["lines"]
    else:
        raise _Unsupported(state["form"])
    grouped = {}
    order = []
    plain_docs = []
    intermediate = False
    for text, tag in pairs:
        kind = tag[0]
        if kind == "extract":
            key, field = ("doc", tag[1]), (tag[2], tag[3])
        elif kind == "missing":
            key, field = ("entity", tag[1]), (tag[2], "無い")
        elif kind == "contradiction":
            key = ("entity", tag[1])
            field = (tag[2], "≠".join(tag[3]))
        elif kind in ("claim", "fact"):
            key, field = ("entity", tag[1]), (tag[2], tag[3])
        elif kind == "derived":
            entries = [(("entity", tag[1]), ("根拠", tag[2])),
                       (("entity", tag[2]), ("帰結", tag[1]))]
            intermediate = True
            for key, field in entries:
                if key not in grouped:
                    grouped[key] = []
                    order.append(key)
                grouped[key].append(field)
            continue
        else:
            fields = []
            for token in text.split():
                label, sep, value = token.partition("=")
                if sep and label and value:
                    fields.append((label, value))
            plain_docs.append(fields)
            continue
        intermediate = True
        if key not in grouped:
            grouped[key] = []
            order.append(key)
        grouped[key].append(field)
    if intermediate:
        return [grouped[key] for key in order]
    return plain_docs


_LINE_PATTERNS = (
    ("extract", re.compile(r"(\d+):([^\s=|]+)=([^\s=|]+)")),
    ("missing", re.compile(r"([^\s、。]+)に([^\s、。]+)が無い")),
    ("contradiction",
     re.compile(r"([^\s、。：:]+)の([^\s、。：:]+): (.+)")),
    ("verdict", re.compile(r"([^\s=|]+)=(一致|分岐)")),
    ("fact", re.compile(
        r"([^\s、。：:]+)の([^\s、。：:]+)は([^\s、。：（]+)"
        r"(?:（資料\d+）)?")),
    ("derived", re.compile(r"([^\s、。]+)（([^\s、。]+)から）")),
)


def _tag_line(text):
    """Semantic tag of a line that came back through plain text.

    Only used after a text round-trip (join then split), where the
    construction tag was lost; the line forms themselves are the
    stage output grammar.
    """
    if text in _SENTINELS:
        return ("plain",)
    for kind, pattern in _LINE_PATTERNS:
        match = pattern.fullmatch(text)
        if not match:
            continue
        groups = match.groups()
        if kind == "extract":
            return ("extract", int(groups[0]), groups[1], groups[2])
        if kind == "contradiction":
            return ("contradiction", groups[0], groups[1],
                    tuple(v for v in groups[2].split("≠") if v))
        return (kind, *groups)
    return ("plain",)


def _fact_act(act, state):
    facts, question = _state_facts(state)
    if act == "claims":
        seen = []
        for index, entity, attr, value in facts:
            pair = (f"{entity}の{attr}は{value}（資料{index + 1}）",
                    ("claim", entity, attr, value))
            if pair not in seen:
                seen.append(pair)
        # An empty table answers the sentinel, not an empty list:
        # a previous stage that reported nothing still leaves a
        # checkable final answer.
        return _lines(sorted(seen)) if seen \
            else _plain_lines(["事実なし"])
    if act == "summarize":
        seen = []
        for _index, entity, attr, value in facts:
            pair = (f"{entity}の{attr}は{value}",
                    ("fact", entity, attr, value))
            if pair not in seen:
                seen.append(pair)
        return _lines(sorted(seen)) if seen \
            else _plain_lines(["事実なし"])
    if act == "contradict":
        by_key = {}
        for _index, entity, attr, value in facts:
            by_key.setdefault((entity, attr), set()).add(value)
        pairs = [(f"{entity}の{attr}: {'≠'.join(sorted(values))}",
                  ("contradiction", entity, attr,
                   tuple(sorted(values))))
                 for (entity, attr), values in sorted(by_key.items())
                 if len(values) > 1]
        return _lines(pairs) if pairs else _plain_lines(["矛盾なし"])
    if act == "missing":
        have = {}
        for _index, entity, attr, _value in facts:
            have.setdefault(entity, set()).add(attr)
        if question is not None:
            required = list(question["required"])
        else:
            required = sorted({attr for attrs in have.values()
                               for attr in attrs})
        pairs = [(f"{entity}に{attr}が無い", ("missing", entity, attr))
                 for entity in sorted(have) for attr in required
                 if attr not in have[entity]]
        return _lines(pairs) if pairs else _plain_lines(["不足なし"])
    if act == "select":
        fields = {}
        counts = {}
        for _index, entity, attr, value in facts:
            fields.setdefault(entity, {})[attr] = value
            counts[entity] = counts.get(entity, 0) + 1
        if question is None:
            if not fields:
                return _plain_lines(["条件が無い"])
            most = max(counts.values())
            chosen = sorted(entity for entity, count in counts.items()
                            if count == most)
            return _plain_lines(chosen or ["該当なし"])
        attr, value = question["condition"]
        order_attr = question["order_attr"]
        chosen = [entity for entity, entity_fields in fields.items()
                  if entity_fields.get(attr) == value]

        def key(entity):
            raw = fields[entity].get(order_attr, "")
            return (float(raw)
                    if re.fullmatch(r"-?\d+(\.\d+)?", raw)
                    else float("inf"), entity)

        return _plain_lines(sorted(chosen, key=key) or ["該当なし"])
    raise _Unsupported(act)  # pragma: no cover


def _research_act(act, variant, state):
    docs = _state_labelled(state)
    if act == "compare":
        labels = []
        for fields in docs:
            for label, _value in fields:
                if label not in labels:
                    labels.append(label)
        pairs = []
        for label in labels:
            values = [dict(fields).get(label) for fields in docs]
            agree = len(docs) >= 2 and all(
                value is not None for value in values) and \
                len(set(values)) == 1
            result = "一致" if agree else "分岐"
            pairs.append((f"{label}={result}",
                          ("verdict", label, result)))
    else:  # extract
        pairs = [(f"{index + 1}:{label}={value}",
                  ("extract", index + 1, label, value))
                 for index, fields in enumerate(docs)
                 for label, value in fields]
    if not pairs:
        pairs = [(("判定なし" if act == "compare" else "抽出なし"),
                  ("plain",))]
    if variant in ("join", "text_join"):
        return {"form": "text",
                "text": " ".join(text for text, _tag in pairs)}
    return _lines(pairs)


def _infer_act(state):
    if state["form"] == "infer":
        known = set(state["known"])
        rules = list(state["rules"])
    elif state["form"] == "lines":
        known, rules = set(), []
        for text, _tag in state["lines"]:
            rule = re.fullmatch(r"([^\s、。]+)ならば([^\s、。]+)である",
                                text)
            if rule:
                rules.append(rule.groups())
                continue
            fact = re.fullmatch(r"([^\s、。]+)である", text)
            if fact and "の" not in fact.group(1):
                known.add(fact.group(1))
    else:
        raise _Unsupported(state["form"])
    initial, derived = set(known), {}
    changed = True
    while changed:
        changed = False
        for premise, conclusion in rules:
            if premise in known and conclusion not in known:
                known.add(conclusion)
                derived[conclusion] = premise
                changed = True
    pairs = [(f"{fact}（{derived[fact]}から）",
              ("derived", fact, derived[fact]))
             for fact in sorted(derived) if fact not in initial]
    return _lines(pairs) if pairs else _plain_lines(["導ける事実なし"])



def _fmt_number(number):
    return str(int(number)) if float(number) == int(number) \
        else str(float(number))


def _numeric(raw):
    return float(raw) if isinstance(raw, str) and re.fullmatch(
        r"-?\d+(?:\.\d+)?", raw) else None


def _table_lines(rows, facts):
    """Aggregate by category, or by attribute without categories.

    Native rows carry 分類/数量; an intermediate table without
    them is aggregated by attribute instead (entries per attribute,
    summed when every value is numeric) -- the question is derived
    from the table the previous stage left, as missing/select do.
    """
    if any("分類" in fields for fields in rows.values()):
        groups = {}
        for fields in rows.values():
            category = fields.get("分類")
            if category is None:
                continue
            count, total, seen = groups.get(category, (0, 0.0, False))
            quantity = _numeric(fields.get("数量", ""))
            groups[category] = (
                count + 1, total + (quantity or 0.0),
                seen or quantity is not None)
        out = []
        for category in sorted(groups):
            count, total, seen = groups[category]
            out.append(f"{category}の件数は{count}")
            if seen:
                out.append(f"{category}の合計は{_fmt_number(total)}")
        return _plain_lines(out)
    if not facts:
        return _plain_lines(["集計なし"])
    by_attr = {}
    for _index, entity, attr, value in facts:
        by_attr.setdefault(attr, set()).add((entity, value))
    out = []
    for attr in sorted(by_attr):
        entries = by_attr[attr]
        out.append(f"{attr}の件数は{len(entries)}")
        numbers = [_numeric(value) for _entity, value in entries]
        if all(number is not None for number in numbers):
            out.append(f"{attr}の合計は{_fmt_number(sum(numbers))}")
    return _plain_lines(out)


def _state_action_lines(current, goal, actions, costs):
    """Goal-reaching first, then cheapest, then smallest name.

    Every stated action also gets a 判定 line, so a following
    stage sees the whole decision, not only the winner.
    """
    candidates = [(name, eff) for name, (pre, eff) in actions.items()
                  if pre == current]
    if not candidates:
        return _plain_lines(["行動なし"])
    name, eff = sorted(
        candidates,
        key=lambda item: (0 if item[1] == goal else 1,
                          costs.get(item[0], float("inf")),
                          item[0]))[0]
    cost = costs.get(name)
    out = [f"{current}の行動は{name}", f"{current}の遷移先は{eff}",
           f"{current}の費用は"
           f"{_fmt_number(cost) if cost is not None else '不明'}"]
    for other in sorted(actions):
        other_cost = costs.get(other)
        out.append(f"{other}の判定は"
                   f"{'採用' if other == name else '不採用'}")
        out.append(f"{other}の遷移先は{actions[other][1]}")
        out.append(f"{other}の費用は"
                   f"{_fmt_number(other_cost) if other_cost is not None else '不明'}")
    return _plain_lines(out)


def _dialogue_lines(cues, intent_of):
    """Majority intent per utterance, ties to the smallest intent.

    The smallest winning cue is the 根拠; an utterance whose cues
    name no intent is 不明 with no 根拠 line, not dropped.
    """
    out = []
    for utterance in sorted(cues):
        votes = {}
        for cue in cues[utterance]:
            intent = intent_of.get(cue)
            if intent is not None:
                votes.setdefault(intent, []).append(cue)
        if not votes:
            out.append(f"{utterance}の意図は不明")
            out.append(f"{utterance}の手がかり数は{len(cues[utterance])}")
            continue
        intent = sorted(votes, key=lambda i: (-len(votes[i]), i))[0]
        out.append(f"{utterance}の意図は{intent}")
        out.append(f"{utterance}の根拠は{sorted(votes[intent])[0]}")
        out.append(f"{utterance}の手がかり数は{len(cues[utterance])}")
    return _plain_lines(out)


def _procedure_record_lines(steps, recorded, stamps):
    out = []
    for position, step in enumerate(steps):
        status = recorded.get(step, "未了")
        if status != "完了":
            verdict = "未了"
        elif any(recorded.get(earlier) != "完了"
                 for earlier in steps[:position]):
            verdict = "順序違反"
        elif step in stamps and any(
                stamps.get(earlier, float("-inf")) > stamps[step]
                for earlier in steps[:position]):
            verdict = "順序違反"
        else:
            verdict = "順序通り"
        out.append(f"{step}の順序は{position + 1}")
        out.append(f"{step}の状態は{status}")
        if step in stamps:
            out.append(f"{step}の時刻は{_fmt_number(stamps[step])}")
        out.append(f"{step}の判定は{verdict}")
    return _plain_lines(out or ["記録なし"])


def _record_lines(pairs):
    """One current value per entity/attribute; latest record wins.

    ``pairs`` are ((sequence, document_index), entity, attr,
    value); ties go to the later document.  Intermediate lines
    carry no 記録順, so their line order is the record order --
    the same rule, not a special case.
    """
    best = {}
    for key, entity, attr, value in pairs:
        if (entity, attr) not in best or \
                key >= best[(entity, attr)][0]:
            best[(entity, attr)] = (key, value)
    out = [f"{entity}の{attr}は{best[(entity, attr)][1]}"
           for entity, attr in sorted(best)]
    return _plain_lines(out or ["記録なし"])


def _open_act(act, state):
    """Open-learning act over its native world or intermediate lines."""
    form = state["form"]
    if act == "table":
        if form == "table":
            rows, facts = {}, []
            for entity, category, quantity in state["entries"]:
                fields = rows.setdefault(entity, {})
                if category is not None:
                    fields["分類"] = category
                    facts.append((0, entity, "分類", category))
                if quantity is not None:
                    fields["数量"] = str(quantity)
                    facts.append((0, entity, "数量", str(quantity)))
            return _table_lines(rows, facts)
        facts, _question = _state_facts(state)
        rows = {}
        for _index, entity, attr, value in facts:
            rows.setdefault(entity, {})[attr] = value
        return _table_lines(rows, facts)
    if act == "state_action":
        if form == "state_action":
            actions = {}
            costs = {}
            for name, pre, eff, cost in state["actions"]:
                actions.setdefault(name, (pre, eff))
                costs[name] = float(cost)
            return _state_action_lines(
                state["current"], state["goal"], actions, costs)
        facts, _question = _state_facts(state)
        if not facts:
            return _plain_lines(["行動なし"])
        # Without the native sentences, the intermediate table's
        # fullest entity is the state and its first attribute the
        # action taken from it.
        fields = {}
        for _index, entity, attr, value in facts:
            fields.setdefault(entity, []).append((attr, value))
        here = sorted(fields, key=lambda e: (-len(fields[e]), e))[0]
        attr, value = sorted(fields[here])[0]
        out = [f"{here}の行動は{attr}", f"{here}の遷移先は{value}",
               f"{here}の費用は{len(fields[here])}"]
        for other in sorted(fields):
            other_attr, other_value = sorted(fields[other])[0]
            out.append(f"{other}の判定は"
                       f"{'採用' if other == here else '不採用'}")
            out.append(f"{other}の遷移先は{other_value}")
            out.append(f"{other}の費用は{len(fields[other])}")
        return _plain_lines(out)
    if act == "dialogue":
        if form == "dialogue":
            cues = {}
            for utterance, heard in state["heard"]:
                cues.setdefault(utterance, []).extend(heard)
            return _dialogue_lines(cues, dict(state["mapping"]))
        facts, _question = _state_facts(state)
        cues, intent_of = {}, {}
        for _index, entity, attr, value in facts:
            if attr == "手がかり":
                cues.setdefault(entity, []).append(value)
            elif attr == "意図":
                intent_of[entity] = value
        if cues:
            return _dialogue_lines(cues, intent_of)
        if not facts:
            return _plain_lines(["意図なし"])
        # Without cue facts, each entity is classified by its most
        # frequent value; the smallest attribute carrying it is
        # the 根拠.
        fields = {}
        for _index, entity, attr, value in facts:
            fields.setdefault(entity, []).append((attr, value))
        out = []
        for entity in sorted(fields):
            counts = {}
            for _attr, value in fields[entity]:
                counts[value] = counts.get(value, 0) + 1
            intent = sorted(counts,
                            key=lambda v: (-counts[v], v))[0]
            root = sorted(attr for attr, value in fields[entity]
                          if value == intent)[0]
            out.append(f"{entity}の意図は{intent}")
            out.append(f"{entity}の根拠は{root}")
            out.append(f"{entity}の手がかり数は{len(fields[entity])}")
        return _plain_lines(out)
    if act == "procedure_record":
        if form == "procedure_record":
            return _procedure_record_lines(
                state["steps"], state["recorded"], state["stamps"])
        facts, _question = _state_facts(state)
        if not facts:
            return _plain_lines(["記録なし"])
        # Without the 手順 sentence, entities are ordered by their
        # 順序 fact when present and judged against their position.
        fields = {}
        for _index, entity, attr, value in facts:
            fields.setdefault(entity, {})[attr] = value

        def order_key(entity):
            number = _numeric(fields[entity].get("順序", ""))
            return (number if number is not None else float("inf"),
                    entity)

        out = []
        for position, entity in enumerate(
                sorted(fields, key=order_key)):
            status = fields[entity].get("状態", "完了")
            declared = _numeric(fields[entity].get("順序", ""))
            if status != "完了":
                verdict = "未了"
            elif declared is not None and declared != position + 1:
                verdict = "順序違反"
            else:
                verdict = "順序通り"
            out.append(f"{entity}の順序は{position + 1}")
            out.append(f"{entity}の状態は{status}")
            stamp = _numeric(fields[entity].get("時刻", ""))
            if stamp is not None:
                out.append(f"{entity}の時刻は{_fmt_number(stamp)}")
            out.append(f"{entity}の判定は{verdict}")
        return _plain_lines(out)
    if act == "record":
        if form == "record":
            return _record_lines(
                ((seq, index), entity, attr, value)
                for index, (seq, entry_facts)
                in enumerate(state["entries"])
                for entity, attr, value in entry_facts)
        facts, _question = _state_facts(state)
        return _record_lines(
            ((index, index), entity, attr, value)
            for index, entity, attr, value in facts)
    raise _Unsupported(act)  # pragma: no cover


def _text_act(act, state):
    """Text-input stage meanings, parsed from the native template.

    The template grammar is the stage's input meaning; the answer
    is computed from the parsed structure (order constraints,
    causal chain, claim against facts, plan search, numeric rule,
    constrained choice, glossary substitution).
    """
    if state["form"] != "text":
        raise _Unsupported(state["form"])
    text = state["text"]
    if act == "translate":
        glossary = {}
        match = re.search(r"用語対応は([^。]+)である。", text)
        if match:
            for pair in match.group(1).split("、"):
                pair_match = re.fullmatch(r"([^\s、。]+)が([^\s、。]+)",
                                          pair.strip())
                if pair_match:
                    glossary[pair_match.group(1)] = pair_match.group(2)
        sentence = re.search(r"文は([^。]+)である。", text)
        if not sentence:
            return {"form": "text", "text": "文が無い"}
        return {"form": "text", "text": " ".join(
            glossary.get(token, token)
            for token in sentence.group(1).split())}
    if act == "procedure":
        match = re.search(r"手順は([^。]+)である。", text)
        if not match:
            return _plain_lines(["手順が無い"])
        steps = [step.strip() for step in match.group(1).split("、")
                 if step.strip()]
        before = {step: set() for step in steps}
        for first, second in re.findall(
                r"([^\s、。]+)は([^\s、。]+)より前に行う。", text):
            if first in before and second in before:
                before[second].add(first)
        out, done = [], set()
        while len(out) < len(steps):
            ready = sorted(step for step in steps
                           if step not in done and before[step] <= done)
            if not ready:
                return _plain_lines(["順序を決められない"])
            out.append(ready[0])
            done.add(ready[0])
        return _plain_lines(out)
    if act == "explain":
        edges, goal = {}, None
        for cause, effect in re.findall(
                r"([^\s、。]+)が起きると([^\s、。]+)が起きる。", text):
            edges.setdefault(effect, []).append(cause)
        match = re.search(r"質問は([^\s、。]+)の原因である。", text)
        if match:
            goal = match.group(1)
        if goal is None:
            return _plain_lines(["質問が無い"])
        queue = deque([[goal]])
        seen = {goal}
        while queue:
            path = queue.popleft()
            causes = sorted(edges.get(path[0], []))
            if not causes:
                return _plain_lines(
                    ["→".join(path)] if len(path) > 1
                    else ["原因が無い"])
            for cause in causes:
                if cause not in seen:
                    seen.add(cause)
                    queue.append([cause, *path])
        return _plain_lines(["原因が無い"])
    if act == "verify":
        match = re.search(
            r"主張は([^\s、。]+)の([^\s、。]+)が([^\s、。]+)であること。",
            text)
        if not match:
            return _plain_lines(["主張が無い"])
        entity, attr, value = match.groups()
        evidence = [found for found_entity, found_attr, found in
                    re.findall(r"([^\s、。]+)の([^\s、。]+)は"
                               r"([^\s、。]+)である。", text)
                    if found_entity == entity and found_attr == attr]
        if value in evidence:
            return _lines([("支持される", ("plain",)),
                           (f"{entity}の{attr}は{value}",
                            ("fact", entity, attr, value))])
        if evidence:
            return _lines([("反する", ("plain",)),
                           (f"{entity}の{attr}は{evidence[0]}",
                            ("fact", entity, attr, evidence[0]))])
        return _plain_lines(["根拠が無い", "根拠なし"])
    if act == "plan":
        start = re.search(r"現在は([^\s、。]+)である。", text)
        goal = re.search(r"目標は([^\s、。]+)である。", text)
        if not start or not goal:
            return _plain_lines(["現在か目標が無い"])
        actions = {}
        for name, pre, eff in re.findall(
                r"行動([^\s、。]+)は([^\s、。]+)のときに"
                r"([^\s、。]+)にする。", text):
            actions.setdefault(pre, []).append((name, eff))
        for pre in actions:
            actions[pre].sort()
        queue = deque([(start.group(1), [])])
        seen = {start.group(1)}
        while queue:
            current, path = queue.popleft()
            if current == goal.group(1):
                return _plain_lines(path or ["既に目標"])
            for name, eff in actions.get(current, []):
                if eff not in seen:
                    seen.add(eff)
                    queue.append((eff, [*path, name]))
        return _plain_lines(["到達できない"])
    if act == "predict":
        history = re.search(r"履歴は([^。]+)である。", text)
        if not history:
            return _plain_lines(["履歴が無い"])
        values = [float(item) for item in re.findall(
            r"-?\d+(?:\.\d+)?", history.group(1))]
        if not values:
            return _plain_lines(["履歴が無い"])
        add = re.search(r"規則は前の値に(-?\d+(?:\.\d+)?)を加える"
                        r"ことである。", text)
        mul = re.search(r"規則は前の値を(-?\d+(?:\.\d+)?)倍する"
                        r"ことである。", text)
        if add:
            nxt = values[-1] + float(add.group(1))
        elif mul:
            nxt = values[-1] * float(mul.group(1))
        else:
            return _plain_lines(["規則が無い"])
        return _plain_lines(
            [str(int(nxt)) if nxt == int(nxt) else str(nxt)])
    if act == "choose":
        limit = re.search(r"制約は費用が(\d+(?:\.\d+)?)以下であること。",
                          text)
        if not limit:
            return _plain_lines(["制約が無い"])
        options = []
        for name, cost, effect in re.findall(
                r"案([^\s、。]+)の費用は(\d+(?:\.\d+)?)、"
                r"効果は(\d+(?:\.\d+)?)である。", text):
            if float(cost) <= float(limit.group(1)):
                options.append((name, float(cost), float(effect)))
        if not options:
            return _plain_lines(["条件を満たす案が無い"])
        name, cost, effect = sorted(
            options, key=lambda o: (-o[2], o[1], o[0]))[0]
        fmt = lambda n: str(int(n)) if n == int(n) else str(n)
        return _plain_lines(
            [f"案{name}", f"費用{fmt(cost)}、効果{fmt(effect)}"])
    raise _Unsupported(act)  # pragma: no cover


def _apply_adapter(op, state):
    if op in ("strip", "lower", "upper", "reverse_text"):
        if state["form"] != "text":
            raise _Unsupported(op)
        text = state["text"]
        text = {"strip": text.strip, "lower": text.lower,
                "upper": text.upper,
                "reverse_text": lambda: text[::-1]}[op]()
        return {"form": "text", "text": text}
    if op == "split":
        if state["form"] != "text":
            raise _Unsupported(op)
        return _lines([(token, _tag_line(token))
                       for token in state["text"].split()])
    if state["form"] != "lines":
        raise _Unsupported(op)
    lines = state["lines"]
    if op == "sort_texts":
        return _lines(sorted(lines, key=lambda pair: pair[0]))
    if op == "reverse_texts":
        return _lines(list(reversed(lines)))
    if op in ("first_text", "last_text"):
        if not lines:
            raise _Unsupported(op)
        return {"form": "text",
                "text": lines[0 if op == "first_text" else -1][0]}
    if op == "list_len":
        return {"form": "value", "value": len(lines)}
    raise _Unsupported(op)  # pragma: no cover


def _oracle(items, state):
    """Expected final value for a stage pipeline over one world."""
    seen_stage = False
    for item in items:
        if item[0] == "adapter":
            if seen_stage:
                state = _apply_adapter(item[1], state)
            continue  # pre-stage adapters already applied to input
        _tag, act, variant = item
        seen_stage = True
        if act in ("claims", "summarize", "contradict", "missing",
                   "select"):
            state = _fact_act(act, state)
        elif act in ("compare", "extract"):
            state = _research_act(act, variant, state)
        elif act == "infer":
            state = _infer_act(state)
        elif act in ("table", "state_action", "dialogue",
                     "procedure_record", "record"):
            state = _open_act(act, state)
        else:
            state = _text_act(act, state)
    if state["form"] == "lines":
        return [text for text, _tag in state["lines"]]
    if state["form"] == "text":
        return state["text"]
    if state["form"] == "value":
        return state["value"]
    raise _Unsupported(state["form"])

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


def _lengths_case(dataset, offset):
    rows = _pick(dataset, offset, 4)
    names = [entity for entity, _fields in rows]
    return {"input": names,
            "expected": sum(len(name) for name in names),
            "side": "differ", "form": "names",
            "dataset": dataset["id"], "source_url": dataset["source_url"]}


# First stages whose native world is one specific table: predict and
# choose need the real numeric column (atomic numbers).  Procedure
# uses real procedures and no table at all.
_NUMERIC_FIRST_ACTS = ("predict", "choose")


def _expected_key(expected):
    import json
    return json.dumps(expected, sort_keys=True, ensure_ascii=False,
                      default=str)


def _trivial_candidates(case):
    """Answers a program that does no work could give, by name.

    Defined from the case input and the sentinel vocabulary only,
    never from the expected answer (the constant-majority score is
    the one exception, and it is the definition of majority
    share).  If any of these passes every case, the cases cannot
    tell a working skill from a trivial one.
    """
    value = case["input"]
    candidates = {"identity": value, "empty_list": [],
                  "empty_text": ""}
    if isinstance(value, list) and value:
        candidates["first_line"] = value[0]
        candidates["first_line_list"] = [value[0]]
        candidates["last_line"] = value[-1]
        candidates["last_line_list"] = [value[-1]]
    if isinstance(value, str) and value:
        candidates["first_line"] = value.splitlines()[0]
        candidates["first_line_list"] = [value.splitlines()[0]]
    for sentinel in _SENTINELS:
        candidates[f"sentinel:{sentinel}"] = [sentinel]
        candidates[f"sentinel_text:{sentinel}"] = sentinel
    return candidates


def _discrimination(cases):
    """How much these cases can distinguish work from triviality.

    Distinct expected count alone says a constant program cannot
    pass; it does not say how close a constant or copy-the-input
    program comes, or whether one answer dominates the set.  The
    audit records all three, and ``discriminating`` requires
    distinct >= 2, majority share <= 3/4, and the best trivial
    strategy passing strictly fewer than every case.
    """
    if not cases:
        return {"distinct_expected": 0, "majority_share": None,
                "trivial_best_passed": 0,
                "trivial_best_strategy": None,
                "discriminating": False}
    keys = [_expected_key(case["expected"]) for case in cases]
    counts = {}
    for key in keys:
        counts[key] = counts.get(key, 0) + 1
    majority = max(counts.values())
    scores = {"constant_majority": majority}
    for case in cases:
        for name, answer in _trivial_candidates(case).items():
            if answer == case["expected"]:
                scores[name] = scores.get(name, 0) + 1
    best_name = max(scores, key=lambda name: scores[name])
    return {
        "distinct_expected": len(counts),
        "majority_share": round(majority / len(cases), 4),
        "trivial_best_passed": scores[best_name],
        "trivial_best_strategy": best_name,
        "discriminating": len(counts) >= 2
        and majority * 4 <= len(cases) * 3
        and scores[best_name] < len(cases),
    }


def _build_cases(skill, seen_urls=(), count=8, programs=None):
    """(plan, cases, reason): real-data cases for the exact stages."""
    plan = _skill_plan(skill, programs)
    if plan["kind"] is None:
        return plan, [], plan.get("reason") or "unsupported_shape"
    seen = set(seen_urls)
    if plan["kind"] == "text_lengths":
        datasets = [dataset for dataset in DATASETS
                    if dataset["source_url"] not in seen]
        if not datasets:
            return plan, [], "all_sources_seen"
        cases = [_lengths_case(datasets[offset % len(datasets)],
                               offset * 2 + 1)
                 for offset in range(count)]
        if not _discrimination(cases)["discriminating"]:
            return plan, [], "non_discriminating_cases"
        return plan, cases, None
    first = next(item for item in plan["items"] if item[0] == "stage")
    _tag, act, variant = first
    if act in ("procedure", "procedure_record"):
        # Real procedures, no table: source exclusion does not apply.
        datasets = [None]
    elif act in _NUMERIC_FIRST_ACTS:
        datasets = [dataset for dataset in DATASETS
                    if dataset["id"] == "elements"
                    and dataset["source_url"] not in seen]
    else:
        datasets = [dataset for dataset in DATASETS
                    if dataset["source_url"] not in seen]
    if not datasets:
        return plan, [], "all_sources_seen"
    program = (skill or {}).get("executable_representation") or {}
    cases = []
    # Expanded line forms do not align document-by-document with
    # the structured state, so a pre-stage adapter (which permutes
    # documents) keeps the table form it can permute exactly.
    has_pre_adapter = any(item[0] == "adapter"
                          for item in plan["items"][:next(
                              i for i, item in enumerate(plan["items"])
                              if item[0] == "stage")])
    render_forms = ("table", "sentence", "colon", "table")

    def build(extra_required):
        built = []
        for index in range(count):
            dataset = datasets[index % len(datasets)]
            # Stride 5: parity alternates (verify claim true/false,
            # procedure shuffled/ordered) and the fact/labelled
            # patterns cycle instead of repeating two of them.
            offset = index * 5 + 1
            state = _initial_state(
                act, variant,
                dataset if dataset is not None else DATASETS[0],
                offset if dataset is not None else index,
                case_index=index, extra_required=extra_required)
            render_form = "table" if has_pre_adapter else \
                render_forms[index % len(render_forms)]
            rendered = _render_input(state, act, variant, offset,
                                     form=render_form)
            state, rendered = _apply_pre_stage_adapters(
                plan["items"], state, rendered)
            expected = _oracle(plan["items"], state)
            if plan["base"] == "const":
                # The skill ignores its input; feed a neutral value
                # of its declared type and judge its constant answer
                # against the real-data expectation.
                rendered = {"texts": [], "text": "", "num": 0,
                            "bool": False, "nums": [],
                            "graph": {}}.get(
                                program.get("input_type"), [])
            built.append({
                "input": rendered, "expected": expected,
                "side": "agree" if index % 2 == 1 else "differ",
                "form": render_form if state["form"] == "labelled"
                else state["form"],
                "dataset": dataset["id"] if dataset else "procedure",
                "source_url": dataset["source_url"] if dataset
                else None})
        return built

    try:
        cases = build(False)
        if not _discrimination(cases)["discriminating"] and act in (
                "claims", "summarize", "contradict", "missing",
                "select"):
            # A chain like missing->contradict answers the same
            # sentinel on every ordinary case.  Adding a required
            # item nobody carries makes the differing side produce
            # varying work; only if that still cannot discriminate
            # is the skill unmeasured below.
            cases = build(True)
    except _Unsupported:
        return plan, [], "unsupported_shape"
    if not _discrimination(cases)["discriminating"]:
        # A constant, sentinel-only or copy-the-input program
        # would pass (or one answer dominates the set), so these
        # cases cannot verify anything.
        return plan, [], "non_discriminating_cases"
    return plan, cases, None


def build_cases(skill, *, seen_urls=(), count=8, programs=None):
    """Real-data cases for one skill; [] when no builder fits.

    Returns (kind, cases) where kind is the ordered stage sequence
    (e.g. "contradict+missing"), or (None, []) for a shape with no
    real-data case builder.
    """
    plan, cases, _reason = _build_cases(
        skill, seen_urls=seen_urls, count=count, programs=programs)
    return plan["kind"], cases


def _call_targets(ast, found=None):
    found = set() if found is None else found
    if isinstance(ast, dict):
        if ast.get("op") == "call" and isinstance(
                ast.get("skill"), str):
            found.add(ast["skill"])
        for value in ast.values():
            _call_targets(value, found)
    elif isinstance(ast, list):
        for value in ast:
            _call_targets(value, found)
    return found


def _program_digest(skill, programs):
    """Digest of the program (and called parts) that was judged.

    An unmeasured shape stays unmeasured only while this digest
    and the judge version are unchanged; a changed program is a
    new shape and is measured again without waiting for a judge
    version bump.
    """
    program = (skill or {}).get("executable_representation") or {}
    targets = _call_targets(program.get("ast"))
    parts = [program, {target: (programs or {}).get(target)
                       for target in sorted(targets)}]
    try:
        return digest(parts)
    except Exception:
        # A non-JSON program still needs a change detector, or an
        # unmeasured shape would park forever.
        import hashlib
        return hashlib.sha256(
            repr(parts).encode("utf-8")).hexdigest()


# Why an unmeasured skill becomes measurable again.  Recorded on
# the judgement so the exit condition is visible in numbers, not
# only in this code.
_RECHECK_CONDITIONS = {
    "unknown_call": "called_skill_inherited",
    "all_sources_seen": "unseen_source_available",
    "unsupported_shape": "program_or_judge_change",
    "non_discriminating_cases": "program_or_judge_change",
}


def verify_skill(skill, skills_by_id, *, seen_urls=()):
    """Run one adopted skill over real-data cases for its stages.

    Returns a small record: status verified / missed / unmeasured,
    the ordered stage sequence, the judge version, score, case
    count, datasets used.  Case inputs and expected answers stay out
    of the record (aggregate only), matching the
    baseline/contribution recording rule.  A shape the oracle cannot
    build cases for is unmeasured, never missed.
    """
    plan, cases, reason = _build_cases(
        skill, seen_urls=seen_urls, programs=skills_by_id)
    record = {"kind": plan["kind"], "stages": plan["stages"],
              "judge_version": JUDGE_VERSION, "at": now(),
              "program_digest": _program_digest(skill, skills_by_id)}
    if not cases:
        reason = reason or "unsupported_shape"
        return {**record, "status": STATUS_UNMEASURED, "cases": 0,
                "passed": 0, "score": None, "reason": reason,
                "recheck_condition": _RECHECK_CONDITIONS.get(
                    reason, "next_sweep")}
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
    return {**record,
            "status": STATUS_VERIFIED if passed == len(cases)
            else STATUS_MISSED,
            "cases": len(cases), "passed": passed, "errors": errors,
            "score": round(passed / len(cases), 4),
            **_discrimination(cases),
            "sides": sorted({case.get("side") for case in cases
                             if case.get("side")}),
            "forms": sorted({case.get("form") for case in cases
                             if case.get("form")}),
            "datasets": sorted({case["dataset"] for case in cases})}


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
    from ..cognition.signal_adapter import prevention_reflection
    candidate = {
        "id": candidate_id, "kind": "signal_candidate",
        "signal_type": "experience", "cluster_key": cluster,
        # Same weight as a later-verified document candidate
        # (signal_adapter.DOCUMENT_WEIGHT + count/10), not inflated:
        # presentation round-robin gives it its slot either way.
        "score": 3.1, "threshold": 1.0,
        "failure_origin": "practical_miss",
        "prevention_reflection": prevention_reflection("practical_miss"),
        "evidence": {"count": 1, "kind": "practical_miss",
                     "origin": "practical_miss",
                     "source": "practical_verification",
                     "status": record.get("status"),
                     "skill_id": skill.get("id"),
                     "skill_task": skill.get("task"),
                     "stages": record.get("stages"),
                     "passed": record.get("passed"),
                     "cases": record.get("cases"),
                     "score": record.get("score"),
                     "judge_version": record.get("judge_version"),
                     "outcome": "missed_on_real_data"},
        "label": (f"実資料で空振りしたスキル: {skill.get('task')}"
                  f"（{record.get('passed')}/{record.get('cases')}）"),
        "experience": (
            "実資料テストの集計（結論ではない）: 採用済みスキルが"
            f"実資料{record.get('cases')}件中{record.get('passed')}件しか"
            "通らなかった。どの行為があれば防げたか、何を学ぶかは"
            "未判定。候補を出すことは必須ではない。"),
        "state": "pending", "created_at": now(),
    }
    store.put("operational", candidate_id, candidate)
    return candidate_id


def _invalidate_miss_candidates(store, skill, previous, record):
    """Mark candidates a misjudgement created as invalidated.

    Called when a skill previously judged missed is no longer
    missed on recheck (typically after a judge-version change):
    the miss that created those candidates did not stand.  History
    is kept -- the candidate row stays with an invalidation record
    saying 誤判定により無効 -- and a still-pending candidate also
    leaves the pending state so it is never chosen for learning.
    A candidate already admitted/finished keeps its state (that
    history happened) and only gains the invalidation record.
    Returns the invalidated candidate ids.
    """
    cluster = f"practical_miss:{skill.get('id')}"
    invalidated = []
    for key, row in store.rows("operational", 1000,
                               kind="signal_candidate"):
        if not isinstance(row, dict):
            continue
        if row.get("cluster_key") != cluster or row.get("invalidated"):
            continue
        evidence = row.get("evidence") or {}
        if evidence.get("kind") not in (None, "practical_miss"):
            continue
        updated = {**row,
                   "invalidated": {
                       "reason": "誤判定により無効",
                       "at": now(),
                       "skill_id": skill.get("id"),
                       "previous_status": STATUS_MISSED,
                       "previous_kind": previous.get("kind"),
                       "previous_judge_version":
                           previous.get("judge_version"),
                       "new_status": record.get("status"),
                       "new_kind": record.get("kind"),
                       "judge_version": record.get("judge_version")},
                   "invalidated_reason": "誤判定により無効",
                   "invalidated_at": now()}
        if row.get("state") == "pending":
            updated["state"] = "invalidated"
        store.put("operational", row.get("id") or key, updated)
        invalidated.append(row.get("id") or key)
    return invalidated


def _record_summary(record):
    if not isinstance(record, dict) or not record.get("status"):
        return None
    return {field: record.get(field) for field in (
        "status", "kind", "case_kind", "stages", "judge_version",
        "score", "cases", "passed", "reason", "recheck_condition",
        "program_digest", "at")
        if record.get(field) is not None}


def _needs_recheck(previous, skill=None, programs=None,
                   seen_urls=None):
    """Whether a skill's recorded judgement must be rechecked.

    Unverified skills always, and any skill judged under an older
    judge version -- missed and verified alike, because a wrong
    case can pass as easily as fail.  Records with no judge
    version predate versioning (version 1).

    An unmeasured skill is not parked until the next judge
    version: each reason has its own exit condition, checked
    against the current state every sweep.  ``unknown_call``
    rechecks once every called skill is inherited;
    ``all_sources_seen`` once a source in its dataset pool is
    unseen again; ``unsupported_shape`` once the program (or a
    called part) changed, which the program digest detects.  A
    judgement recorded before digests existed rechecks once so
    the digest is stamped.  An unknown reason rechecks rather
    than parking the skill.
    """
    if not isinstance(previous, dict) or \
            previous.get("status") not in (
                STATUS_VERIFIED, STATUS_MISSED, STATUS_UNMEASURED):
        return True
    if previous.get("judge_version") != JUDGE_VERSION:
        return True
    if skill is not None and previous.get("program_digest") != \
            _program_digest(skill, programs or {}):
        return True
    if previous.get("status") != STATUS_UNMEASURED:
        return False
    reason = previous.get("reason")
    if reason == "unknown_call":
        if programs is None or skill is None:
            return True
        program = skill.get("executable_representation") or {}
        targets = _call_targets(program.get("ast"))
        return bool(targets) and targets <= set(programs)
    if reason == "all_sources_seen":
        if seen_urls is None:
            return True
        stages = previous.get("stages") or []
        if stages and stages[0] in _NUMERIC_FIRST_ACTS:
            pool = [dataset for dataset in DATASETS
                    if dataset["id"] == "elements"]
        elif stages and stages[0] in ("procedure",
                                      "procedure_record"):
            return True
        else:
            pool = list(DATASETS)
        return any(dataset["source_url"] not in seen_urls
                   for dataset in pool)
    if reason in ("unsupported_shape",
                  "non_discriminating_cases"):
        # Program and judge changes are handled above; with no
        # skill to compare, recheck rather than park it.  A
        # non-discriminating case set for the same program under
        # the same judge would only rebuild the same cases.
        return skill is None
    return True



def _verify_one(store, skill_id, skill, programs, seen):
    """Judge one skill and record it; None when no recheck is due."""
    previous = skill.get("practical_verification")
    if not _needs_recheck(previous, skill, programs, seen):
        return None
    previous = previous if isinstance(previous, dict) else {}
    record = verify_skill(skill, programs, seen_urls=seen)
    # History: every earlier judgement stays on record.  An
    # unchanged judgement rechecked again (e.g. unmeasured
    # while a called part is still missing) is not stacked
    # repeatedly.
    prior_operational = store.get(
        "operational", f"practical:{skill_id}")
    history = []
    summary = None
    if isinstance(prior_operational, dict):
        history = [entry for entry in
                   prior_operational.get("history") or []
                   if isinstance(entry, dict)]
        summary = _record_summary(prior_operational)
        if summary and prior_operational.get("case_kind"):
            # The operational row's "kind" is the row kind; the
            # judgement kind lives in "case_kind".
            summary["kind"] = prior_operational["case_kind"]
    elif previous.get("status") in (
            STATUS_VERIFIED, STATUS_MISSED, STATUS_UNMEASURED):
        summary = _record_summary(previous)
    if summary and summary.get("status") in (
            STATUS_VERIFIED, STATUS_MISSED, STATUS_UNMEASURED):
        def _judgement(entry):
            return {field: entry.get(field) for field in (
                "status", "kind", "judge_version", "score",
                "reason", "program_digest")}
        if _judgement(summary) != _judgement(record) and (
                not history or _judgement(history[-1]) !=
                _judgement(summary)):
            history.append(summary)
    invalidated = []
    if previous.get("status") == STATUS_MISSED and \
            record["status"] != STATUS_MISSED:
        invalidated = _invalidate_miss_candidates(
            store, skill, previous, record)
    updated = {**skill, "practical_verification": {
        "status": record["status"], "at": record["at"],
        "score": record.get("score"), "cases": record.get("cases"),
        "passed": record.get("passed"), "kind": record.get("kind"),
        "stages": record.get("stages"),
        "judge_version": record.get("judge_version"),
        "program_digest": record.get("program_digest"),
        **{field: record[field] for field in (
            "distinct_expected", "majority_share",
            "trivial_best_passed", "trivial_best_strategy",
            "discriminating", "sides", "forms")
           if record.get(field) is not None},
        **({"reason": record["reason"]}
           if record.get("reason") else {}),
        **({"recheck_condition": record["recheck_condition"]}
           if record.get("recheck_condition") else {}),
        "evidence_ref": f"practical:{skill_id}"}}
    store.put("skills", skill_id, updated)
    store.put("operational", f"practical:{skill_id}", {
        **record, "kind": "practical_verification",
        "case_kind": record.get("kind"), "skill_id": skill_id,
        "skill_task": skill.get("task"),
        "previous_status": previous.get("status"),
        "previous_judge_version": previous.get("judge_version"),
        "history": history,
        "invalidated_candidates": invalidated})
    if record["status"] == STATUS_MISSED:
        _miss_candidate(store, skill, record)
    return record


def verify_unverified(store, *, limit=None):
    """Verify inherited skills, rechecking old judge versions.

    Adopted-but-unverified skills (including the ones adopted before
    this gate existed) are confirmed immediately on the next daily
    start; newly adopted skills are picked up by the same sweep.
    Skills judged under an older ``JUDGE_VERSION`` are rechecked
    too -- past missed judgements included -- with the previous
    judgement kept in the operational record's history.  When a
    previously missed skill is no longer missed, the learning
    candidates the misjudgement created are marked
    誤判定により無効 (history kept, pending ones un-pended).
    Returns {skill_id: record} for the skills checked this time.
    One skill raising does not stop the sweep: its error is
    recorded (operational practical-error row, status ``error``
    in the returned record), its previous judgement is left
    untouched so the next sweep retries it, and the remaining
    skills are still checked.
    """
    genome = store.genome()
    inherited_ids = list(genome.get("inherited_skill_ids") or [])
    skills = {}
    load_errors = {}
    for skill_id in inherited_ids:
        try:
            row = store.get("skills", skill_id)
        except Exception as exc:
            load_errors[skill_id] = exc
            continue
        if isinstance(row, dict):
            skills[skill_id] = row
    programs = {skill_id: row["executable_representation"]
                for skill_id, row in skills.items()
                if isinstance(row.get("executable_representation"), dict)}
    seen = seen_source_urls(store)
    checked = {}
    for skill_id in inherited_ids:
        skill = skills.get(skill_id)
        if skill is None and skill_id not in load_errors:
            continue
        try:
            if skill_id in load_errors:
                raise load_errors[skill_id]
            record = _verify_one(store, skill_id, skill, programs,
                                 seen)
        except Exception as exc:
            # Isolate the failure to this skill; recording the
            # error must not itself stop the sweep either.
            record = {"status": "error", "skill_id": skill_id,
                      "error_type": type(exc).__name__,
                      "error": str(exc)[:300],
                      "judge_version": JUDGE_VERSION,
                      "cases": 0, "passed": 0, "score": None,
                      "at": now()}
            try:
                store.put("operational",
                          f"practical-error:{skill_id}",
                          {**record,
                           "kind": "practical_verification_error"})
            except Exception:
                pass
        if record is None:
            continue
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
