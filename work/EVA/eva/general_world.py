"""Mechanism operations for general (non-taste) evaluation tasks.

The independent side renders an unseen synthetic world as free-text prose
(sentences, not label=value rows) and computes the correct answer from
the planted structure.  These operations are the learner-side mechanism:
parse the prose and compute the checkable answer lines.  Which facts
hold, which plan reaches the goal, and so on are computed from the
input, never supplied.  The operator-side oracle in
work/operator/daily_material_author.py recomputes every answer with a
separate implementation and the two must agree before material exists.

Document acts also compose: the answer lines of one act are the next
act's input, so the fact parser reads those intermediate lines back as
a fact table (a summarized fact, a missing line, a contradiction line,
an extracted field, a comparison verdict, a derived fact).  When the
question sentence of the second act (required items, selection
condition) was dropped by the first act, the second act derives its
question from the intermediate table itself -- required items are the
attributes present, selection takes the entities carrying the most
entries -- because the intermediate output is all it may see.  Native
material always carries its question sentence, so single-act answers
on native inputs are unchanged.
"""
from __future__ import annotations

import re
from collections import deque

_FACT = (
    re.compile(r"([^\s、。]+)の([^\s、。]+)は([^\s、。]+)である。"),
    re.compile(r"([^\s、。]+)について、([^\s、。]+)では([^\s、。]+)と報告されている。"),
    re.compile(r"記録では([^\s、。]+)の([^\s、。]+)が([^\s、。]+)となっている。"),
)


def _docs(value):
    return value if isinstance(value, list) else [value]


# Intermediate answer lines of a previous document act, read back as
# facts.  Each form is the exact output shape of its act; a line that
# matches none of them contributes no fact.
_LINE_FACTS = (
    # claims / summarize / verify evidence line
    (re.compile(r"([^\s、。：:]+)の([^\s、。：:]+)は([^\s、。：（]+)"
                r"(?:（資料\d+）)?"), (0, 1, 2)),
    # missing line: the entity lacks the attribute
    (re.compile(r"([^\s、。]+)に([^\s、。]+)が無い"), None),
    # derived fact line from infer
    (re.compile(r"([^\s、。]+)（([^\s、。]+)から）"), None),
)


# Answer lines that state "nothing to report" for their act.  They
# carry no fact for a following act; without naming them here a
# bare-token reading below would invent an entity out of the
# sentinel itself.
_SENTINEL_LINES = frozenset((
    "矛盾なし", "不足なし", "該当なし", "条件が無い",
    "導ける事実なし", "質問が無い", "原因が無い", "主張が無い",
    "支持される", "反する", "根拠が無い", "根拠なし",
    "現在か目標が無い", "既に目標", "到達できない", "手順が無い",
    "順序を決められない", "履歴が無い", "規則が無い", "制約が無い",
    "条件を満たす案が無い", "文が無い", "事実なし",
    "判定なし", "抽出なし",
    # Open-learning families: table / state_action / dialogue /
    # procedure_record / record report-nothing lines.
    "集計なし", "行動なし", "意図なし", "記録なし"))


def _line_facts(index, line, whole_line=False):
    """Facts carried by one intermediate answer line.

    Every document act's answer lines must be readable here, or a
    chain through that act is degenerate by construction: the next
    act sees an empty table and answers constantly, so the chain
    is never supplied however new the act is.  That was the state
    of explain/plan/procedure/predict/choose/select -- exactly the
    acts left unacquired once the fact-table acts were owned, so
    no candidate including a not-yet-owned act could be presented.
    """
    line = line.strip()
    if not line or line in _SENTINEL_LINES:
        return []
    # The shapes below are whole answer lines.  A prose sentence
    # segment that merely looks like one (a bare ``Xである`` fact,
    # say) is native material, not an intermediate line, and must
    # not gain facts the oracle side does not compute.
    match = whole_line and re.fullmatch(
        r"費用(-?\d+(?:\.\d+)?)、効果(-?\d+(?:\.\d+)?)", line)
    if match:  # choose verdict line: cost/effect of the chosen案
        return [(index, "選定案", "費用", match.group(1)),
                (index, "選定案", "効果", match.group(2))]
    if whole_line and "→" in line \
            and not re.search(r"[\s、。]", line):
        # explain answer: the causal chain root→...→goal.
        parts = [part for part in line.split("→") if part]
        if len(parts) >= 2:
            # The root is its own root and has no cause in the
            # chain: carrying it as an entity lets a following
            # missing/compare stage judge the whole chain, not
            # only the entities that have a cause.
            return ([(index, effect, "原因", cause)
                     for cause, effect in zip(parts, parts[1:])]
                    + [(index, parts[-1], "根源", parts[0]),
                       (index, parts[0], "根源", parts[0])])
    if whole_line and re.fullmatch(r"-?\d+(?:\.\d+)?", line):
        # predict answer: the predicted value alone.
        return [(index, "予測", "値", line)]
    match = re.fullmatch(r"([^\s、。：:]+)の([^\s、。：:]+): (.+)", line)
    if match:  # contradiction line: one fact per conflicting value
        entity, attr, values = match.groups()
        return [(index, entity, attr, value)
                for value in values.split("≠") if value]
    match = re.fullmatch(r"(\d+):([^\s=|]+)=([^\s=|]+)", line)
    if match:  # extracted field: value, and which document held it
        number, label, value = match.groups()
        return [(index, label, "値", value),
                (index, label, f"資料{number}", value)]
    match = re.fullmatch(r"([^\s=|]+)=(一致|分岐)", line)
    if match:  # comparison verdict line
        return [(index, match.group(1), "判定", match.group(2))]
    for pattern, order in _LINE_FACTS:
        match = pattern.fullmatch(line)
        if not match:
            continue
        if order is not None:
            groups = match.groups()
            return [(index, groups[order[0]], groups[order[1]],
                     groups[order[2]])]
        if "が無い" in line:
            return [(index, match.group(1), "不足", match.group(2))]
        # Derived fact line: conclusion and premise are both
        # entities in the intermediate table.  Reading only
        # (conclusion, 根拠, premise) made every following
        # missing/compare/contradict stage constant -- all
        # conclusions carry 根拠, no entity carries anything
        # else -- so infer could never head a chain into those
        # acts however the derivation graph varied.  The
        # premise's 帰結 is the same line read from the other
        # end: roots lack 根拠, leaves lack 帰結, branching
        # premises carry several 帰結 values.
        return [(index, match.group(1), "根拠", match.group(2)),
                (index, match.group(2), "帰結", match.group(1))]
    if whole_line and re.fullmatch(r"[^\s、。：:=|]+", line):
        # Bare-token answer line: a plan/procedure step, a selected
        # entity, or the chosen案 (``案<name>``).  Its position in
        # the answer list is the order the act decided, and being
        # listed at all is the selection verdict; both are facts
        # the next act can judge from.  ``index`` is the line's
        # position because each answer line is one input document
        # for the next act.
        name = line[1:] if line.startswith("案") and len(line) > 1 \
            else line
        return [(index, name, "順序", str(index + 1)),
                (index, name, "該当", "有")]
    return []


def _facts(value):
    """[(doc_index, entity, attr, value)] from prose or answer lines."""
    out = []
    for index, doc in enumerate(_docs(value)):
        for sentence in str(doc).split("。"):
            sentence += "。"
            match = _FACT[0].search(sentence)
            if match:
                out.append((index, *match.groups()))
                continue
            match = _FACT[1].search(sentence)
            if match:
                attr, entity, val = match.groups()
                out.append((index, entity, attr, val))
                continue
            match = _FACT[2].search(sentence)
            if match:
                out.append((index, *match.groups()))
                continue
            # No prose fact in this segment: it may be an intermediate
            # answer line from a previous document act.  It is a
            # whole answer line only when the document itself is
            # that line (no sentence terminator, no spaces): each
            # answer line is one input document for the next act.
            whole = "。" not in str(doc) \
                and not re.search(r"\s", str(doc).strip())
            out.extend(_line_facts(index, sentence[:-1],
                                   whole_line=whole))
    return out


def claims(value):
    seen = []
    for index, entity, attr, val in _facts(value):
        line = f"{entity}の{attr}は{val}（資料{index + 1}）"
        if line not in seen:
            seen.append(line)
    # Like every other act, an empty table answers with a
    # sentinel line, not an empty list: a chain whose previous
    # act reported nothing (unreachable plan, no contradiction)
    # still has a checkable final answer.
    return sorted(seen) or ["事実なし"]


def summarize(value):
    seen = []
    for _index, entity, attr, val in _facts(value):
        line = f"{entity}の{attr}は{val}"
        if line not in seen:
            seen.append(line)
    return sorted(seen) or ["事実なし"]


def contradict(value):
    by_key = {}
    for _index, entity, attr, val in _facts(value):
        by_key.setdefault((entity, attr), set()).add(val)
    out = [f"{entity}の{attr}: {'≠'.join(sorted(values))}"
           for (entity, attr), values in sorted(by_key.items())
           if len(values) > 1]
    return out or ["矛盾なし"]


def missing(value):
    required = []
    for doc in _docs(value):
        match = re.search(r"必要な項目は([^。]+)である。", str(doc))
        if match:
            required = [item.strip() for item in
                        match.group(1).split("、") if item.strip()]
    have = {}
    for _index, entity, attr, _val in _facts(value):
        have.setdefault(entity, set()).add(attr)
    if not required:
        # No required-items sentence (it was dropped by a previous
        # act): the intermediate table itself defines what is
        # required -- every attribute that appears for anyone.
        required = sorted({attr for attrs in have.values()
                           for attr in attrs})
    out = [f"{entity}に{attr}が無い"
           for entity in sorted(have) for attr in required
           if attr not in have[entity]]
    return out or ["不足なし"]


def select(value):
    condition = order_attr = None
    for doc in _docs(value):
        match = re.search(
            r"条件は([^\s、。]+)が([^\s、。]+)であること。"
            r"並び順は([^\s、。]+)の小さい順。", str(doc))
        if match:
            condition = (match.group(1), match.group(2))
            order_attr = match.group(3)
    attrs = {}
    counts = {}
    for _index, entity, attr, val in _facts(value):
        attrs.setdefault(entity, {})[attr] = val
        counts[entity] = counts.get(entity, 0) + 1
    if condition is None:
        # No condition sentence (it was dropped by a previous act):
        # select the entities carrying the most entries in the
        # intermediate table.  No table at all keeps the old answer.
        if not attrs:
            return ["条件が無い"]
        most = max(counts.values())
        return sorted(entity for entity, count in counts.items()
                      if count == most) or ["該当なし"]
    chosen = [entity for entity, fields in attrs.items()
              if fields.get(condition[0]) == condition[1]]

    def key(entity):
        raw = attrs[entity].get(order_attr, "")
        return (float(raw) if re.fullmatch(r"-?\d+(\.\d+)?", raw)
                else float("inf"), entity)

    return sorted(chosen, key=key) or ["該当なし"]


def infer(value):
    known, rules = set(), []
    for doc in _docs(value):
        for sentence in str(doc).split("。"):
            rule = re.fullmatch(r"([^\s、。]+)ならば([^\s、。]+)である", sentence)
            if rule:
                rules.append(rule.groups())
                continue
            fact = re.fullmatch(r"([^\s、。]+)である", sentence)
            if fact and "の" not in fact.group(1):
                known.add(fact.group(1))
    initial, derived = set(known), {}
    changed = True
    while changed:
        changed = False
        for premise, conclusion in rules:
            if premise in known and conclusion not in known:
                known.add(conclusion)
                derived[conclusion] = premise
                changed = True
    out = [f"{fact}（{derived[fact]}から）" for fact in sorted(derived)]
    return out or ["導ける事実なし"]


def explain(value):
    edges, goal = {}, None
    for cause, effect in re.findall(
            r"([^\s、。]+)が起きると([^\s、。]+)が起きる。", str(value)):
        edges.setdefault(effect, []).append(cause)
    match = re.search(r"質問は([^\s、。]+)の原因である。", str(value))
    if match:
        goal = match.group(1)
    if goal is None:
        return ["質問が無い"]
    # Shortest causal chain back to a root, lexicographic tie-break.
    queue = deque([[goal]])
    seen = {goal}
    while queue:
        path = queue.popleft()
        causes = sorted(edges.get(path[0], []))
        if not causes:
            return ["→".join(path)] if len(path) > 1 else ["原因が無い"]
        for cause in causes:
            if cause not in seen:
                seen.add(cause)
                queue.append([cause, *path])
    return ["原因が無い"]


def verify(value):
    match = re.search(r"主張は([^\s、。]+)の([^\s、。]+)が([^\s、。]+)であること。",
                      str(value))
    if not match:
        return ["主張が無い"]
    entity, attr, val = match.groups()
    evidence = [(e, a, v) for _i, e, a, v in _facts([value])
                if e == entity and a == attr]
    for _e, _a, found in evidence:
        if found == val:
            return ["支持される", f"{entity}の{attr}は{val}"]
    if evidence:
        return ["反する", f"{entity}の{attr}は{evidence[0][2]}"]
    return ["根拠が無い", "根拠なし"]


def plan(value):
    text = str(value)
    start = re.search(r"現在は([^\s、。]+)である。", text)
    goal = re.search(r"目標は([^\s、。]+)である。", text)
    if not start or not goal:
        return ["現在か目標が無い"]
    actions = {}
    for name, pre, eff in re.findall(
            r"行動([^\s、。]+)は([^\s、。]+)のときに([^\s、。]+)にする。", text):
        actions.setdefault(pre, []).append((name, eff))
    for pre in actions:
        actions[pre].sort()
    queue = deque([(start.group(1), [])])
    seen = {start.group(1)}
    while queue:
        state, path = queue.popleft()
        if state == goal.group(1):
            return path or ["既に目標"]
        for name, eff in actions.get(state, []):
            if eff not in seen:
                seen.add(eff)
                queue.append((eff, [*path, name]))
    return ["到達できない"]


def procedure(value):
    text = str(value)
    match = re.search(r"手順は([^。]+)である。", text)
    if not match:
        return ["手順が無い"]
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
            return ["順序を決められない"]
        out.append(ready[0])
        done.add(ready[0])
    return out


def predict(value):
    text = str(value)
    history = re.search(r"履歴は([^。]+)である。", text)
    if not history:
        return ["履歴が無い"]
    values = [float(item) for item in
              re.findall(r"-?\d+(?:\.\d+)?", history.group(1))]
    add = re.search(r"規則は前の値に(-?\d+(?:\.\d+)?)を加えることである。", text)
    mul = re.search(r"規則は前の値を(-?\d+(?:\.\d+)?)倍することである。", text)
    if add:
        nxt = values[-1] + float(add.group(1))
    elif mul:
        nxt = values[-1] * float(mul.group(1))
    else:
        return ["規則が無い"]
    return [str(int(nxt)) if nxt == int(nxt) else str(nxt)]


def choose(value):
    text = str(value)
    limit = re.search(r"制約は費用が(\d+(?:\.\d+)?)以下であること。", text)
    if not limit:
        return ["制約が無い"]
    options = []
    for name, cost, effect in re.findall(
            r"案([^\s、。]+)の費用は(\d+(?:\.\d+)?)、効果は(\d+(?:\.\d+)?)である。",
            text):
        if float(cost) <= float(limit.group(1)):
            options.append((name, float(cost), float(effect)))
    if not options:
        return ["条件を満たす案が無い"]
    name, cost, effect = sorted(
        options, key=lambda o: (-o[2], o[1], o[0]))[0]
    fmt = lambda n: str(int(n)) if n == int(n) else str(n)
    return [f"案{name}", f"費用{fmt(cost)}、効果{fmt(effect)}"]


def translate(value):
    text = str(value)
    glossary = {}
    match = re.search(r"用語対応は([^。]+)である。", text)
    if match:
        for pair in match.group(1).split("、"):
            pair_match = re.fullmatch(r"([^\s、。]+)が([^\s、。]+)", pair.strip())
            if pair_match:
                glossary[pair_match.group(1)] = pair_match.group(2)
    sentence = re.search(r"文は([^。]+)である。", text)
    if not sentence:
        return "文が無い"
    return " ".join(glossary.get(token, token)
                    for token in sentence.group(1).split())


def _fmt_number(number):
    return str(int(number)) if float(number) == int(number) \
        else str(float(number))


def _numeric(raw):
    return float(raw) if isinstance(raw, str) and re.fullmatch(
        r"-?\d+(?:\.\d+)?", raw) else None


# --- Open-learning families -------------------------------------------
# Each answer is fact lines (``entityのattrはvalue``), the same shape
# claims/summarize emit, so the intermediate-line reader above (and
# the oracle/research readers) read them back as a fact table with no
# new line grammar.  Native worlds plant the structure the act judges;
# when that structure was dropped by a previous act, the act derives
# its question from the intermediate table itself, as missing/select
# already do.


def table(value):
    """Aggregate rows by category: count and quantity sum per group.

    Native rows carry 分類/数量 facts.  Without them (a previous act
    dropped the row structure) the intermediate table is aggregated
    by attribute instead: how many entries each attribute has, and
    their sum when every value is numeric.
    """
    facts = _facts(value)
    rows = {}
    for _index, entity, attr, val in facts:
        rows.setdefault(entity, {})[attr] = val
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
            # A group whose rows carry no quantity has no sum to
            # report; inventing 合計は0 would hide the missing data
            # a following act should be able to judge.
            if seen:
                out.append(f"{category}の合計は{_fmt_number(total)}")
        return out
    if not facts:
        return ["集計なし"]
    by_attr = {}
    for _index, entity, attr, val in facts:
        by_attr.setdefault(attr, set()).add((entity, val))
    out = []
    for attr in sorted(by_attr):
        entries = by_attr[attr]
        out.append(f"{attr}の件数は{len(entries)}")
        numbers = [_numeric(val) for _entity, val in entries]
        if all(number is not None for number in numbers):
            out.append(f"{attr}の合計は{_fmt_number(sum(numbers))}")
    return out


def state_action(value):
    """Decide the next action from the current state.

    Native form states 現在/目標 and 行動<name>は<state>のときに<next>に
    する transitions with a 費用 fact per action.  The decision rule
    is part of the act: an action that reaches the goal wins first,
    then the cheapest, then the lexicographically smallest name.
    Every candidate action also gets a 判定 line so a following act
    sees the whole decision, not only the winner.  Without the native
    sentences, the intermediate table's fullest entity is the state
    and its first attribute the action taken from it.
    """
    text = " ".join(str(doc) for doc in _docs(value))
    current = re.search(r"現在は([^\s、。]+)である。", text)
    goal = re.search(r"目標は([^\s、。]+)である。", text)
    actions = {}
    for name, pre, eff in re.findall(
            r"行動([^\s、。]+)は([^\s、。]+)のときに([^\s、。]+)にする。",
            text):
        actions.setdefault(name, (pre, eff))
    costs = {}
    for _index, entity, attr, val in _facts(value):
        if attr == "費用" and _numeric(val) is not None:
            costs[entity] = _numeric(val)
    if current and actions:
        here = current.group(1)
        target = goal.group(1) if goal else None
        candidates = [(name, eff) for name, (pre, eff)
                      in actions.items() if pre == here]
        if not candidates:
            return ["行動なし"]
        name, eff = sorted(
            candidates,
            key=lambda item: (0 if item[1] == target else 1,
                              costs.get(item[0], float("inf")),
                              item[0]))[0]
        cost = costs.get(name)
        out = [f"{here}の行動は{name}", f"{here}の遷移先は{eff}",
               f"{here}の費用は"
               f"{_fmt_number(cost) if cost is not None else '不明'}"]
        for other in sorted(actions):
            other_cost = costs.get(other)
            out.append(
                f"{other}の判定は{'採用' if other == name else '不採用'}")
            out.append(f"{other}の遷移先は{actions[other][1]}")
            out.append(
                f"{other}の費用は"
                f"{_fmt_number(other_cost) if other_cost is not None else '不明'}")
        return out
    facts = _facts(value)
    if not facts:
        return ["行動なし"]
    fields = {}
    for _index, entity, attr, val in facts:
        fields.setdefault(entity, []).append((attr, val))
    here = sorted(fields, key=lambda e: (-len(fields[e]), e))[0]
    attr, val = sorted(fields[here])[0]
    out = [f"{here}の行動は{attr}", f"{here}の遷移先は{val}",
           f"{here}の費用は{len(fields[here])}"]
    for other in sorted(fields):
        other_attr, other_val = sorted(fields[other])[0]
        out.append(
            f"{other}の判定は{'採用' if other == here else '不採用'}")
        out.append(f"{other}の遷移先は{other_val}")
        out.append(f"{other}の費用は{len(fields[other])}")
    return out


def dialogue(value):
    """Guess each utterance's intent from its planted cues.

    Native form: ``<utterance>の手がかりは<cue>`` facts plus
    ``<cue>の意図は<intent>`` facts; the intent with the most cues
    wins (ties to the smallest intent name), and the smallest winning
    cue is reported as the 根拠.  An utterance whose cues name no
    intent is 不明, not dropped.  Without cue facts, each entity in
    the intermediate table is classified by its most frequent value.
    """
    facts = _facts(value)
    cues = {}
    intent_of = {}
    for _index, entity, attr, val in facts:
        if attr == "手がかり":
            cues.setdefault(entity, []).append(val)
        elif attr == "意図":
            intent_of[entity] = val
    if cues:
        out = []
        for utterance in sorted(cues):
            votes = {}
            for cue in cues[utterance]:
                intent = intent_of.get(cue)
                if intent is not None:
                    votes.setdefault(intent, []).append(cue)
            if not votes:
                # No root cue to report: the 根拠 line is absent, not
                # filled with a placeholder a following act cannot
                # tell from a real root.
                out.append(f"{utterance}の意図は不明")
                out.append(
                    f"{utterance}の手がかり数は{len(cues[utterance])}")
                continue
            intent = sorted(votes,
                            key=lambda i: (-len(votes[i]), i))[0]
            out.append(f"{utterance}の意図は{intent}")
            out.append(f"{utterance}の根拠は{sorted(votes[intent])[0]}")
            out.append(f"{utterance}の手がかり数は{len(cues[utterance])}")
        return out
    if not facts:
        return ["意図なし"]
    fields = {}
    for _index, entity, attr, val in facts:
        fields.setdefault(entity, []).append((attr, val))
    out = []
    for entity in sorted(fields):
        counts = {}
        for _attr, val in fields[entity]:
            counts[val] = counts.get(val, 0) + 1
        intent = sorted(counts, key=lambda v: (-counts[v], v))[0]
        root = sorted(attr for attr, val in fields[entity]
                      if val == intent)[0]
        out.append(f"{entity}の意図は{intent}")
        out.append(f"{entity}の根拠は{root}")
        out.append(f"{entity}の手がかり数は{len(fields[entity])}")
    return out


def procedure_record(value):
    """Organize and check a record of an executed procedure.

    Native form states the required 手順 order plus a 記録 (and
    時刻) fact per completed step.  Each step reports its 順序, its
    状態 (the recorded value, or 未了), and a 判定: 未了 when not
    completed, 順序違反 when an earlier step is incomplete or a
    timestamp runs backwards along the required order, else 順序通り.
    Without the 手順 sentence, entities are ordered by their 順序
    fact when present and judged against their position.
    """
    text = " ".join(str(doc) for doc in _docs(value))
    facts = _facts(value)
    recorded = {}
    stamps = {}
    for _index, entity, attr, val in facts:
        if attr == "記録":
            recorded[entity] = val
        elif attr == "時刻" and _numeric(val) is not None:
            stamps[entity] = _numeric(val)
    match = re.search(r"手順は([^。]+)である。", text)
    if match:
        steps = [step.strip() for step in match.group(1).split("、")
                 if step.strip()]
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
        return out or ["記録なし"]
    if not facts:
        return ["記録なし"]
    fields = {}
    for _index, entity, attr, val in facts:
        fields.setdefault(entity, {})[attr] = val

    def order_key(entity):
        raw = fields[entity].get("順序", "")
        number = _numeric(raw)
        return (number if number is not None else float("inf"), entity)

    out = []
    for position, entity in enumerate(sorted(fields, key=order_key)):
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
    return out


def record(value):
    """Consolidate records: one current value per entity/attribute.

    Each document is one record entry carrying a 記録順 sentence;
    for every (entity, attribute) the value from the highest record
    order wins (ties to the later document), duplicates collapse,
    and the consolidated record is emitted sorted.  Intermediate
    answer lines carry no 記録順, so their document order is the
    record order and the last line for a key wins -- the same rule,
    not a special case.
    """
    sequences = []
    for doc in _docs(value):
        match = re.search(r"記録順は(\d+)である。", str(doc))
        sequences.append(int(match.group(1)) if match else None)
    best = {}
    for index, entity, attr, val in _facts(value):
        sequence = sequences[index] if index < len(sequences) \
            and sequences[index] is not None else index
        key = (sequence, index)
        if (entity, attr) not in best or key >= best[(entity, attr)][0]:
            best[(entity, attr)] = (key, val)
    out = [f"{entity}の{attr}は{best[(entity, attr)][1]}"
           for entity, attr in sorted(best)]
    return out or ["記録なし"]


OPERATIONS = {
    "claims": claims, "summarize": summarize, "infer": infer,
    "explain": explain, "verify": verify, "contradict": contradict,
    "missing": missing, "plan": plan, "procedure": procedure,
    "predict": predict, "select": select, "choose": choose,
    "translate": translate,
    "table": table, "state_action": state_action,
    "dialogue": dialogue, "procedure_record": procedure_record,
    "record": record,
}
