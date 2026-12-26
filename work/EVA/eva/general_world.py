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


def _line_facts(index, line):
    """Facts carried by one intermediate answer line."""
    line = line.strip()
    if not line or line in ("矛盾なし", "不足なし", "該当なし",
                            "条件が無い", "導ける事実なし"):
        return []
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
        return [(index, match.group(1), "根拠", match.group(2))]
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
            # answer line from a previous document act.
            out.extend(_line_facts(index, sentence[:-1]))
    return out


def claims(value):
    seen = []
    for index, entity, attr, val in _facts(value):
        line = f"{entity}の{attr}は{val}（資料{index + 1}）"
        if line not in seen:
            seen.append(line)
    return sorted(seen)


def summarize(value):
    seen = []
    for _index, entity, attr, val in _facts(value):
        line = f"{entity}の{attr}は{val}"
        if line not in seen:
            seen.append(line)
    return sorted(seen)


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


OPERATIONS = {
    "claims": claims, "summarize": summarize, "infer": infer,
    "explain": explain, "verify": verify, "contradict": contradict,
    "missing": missing, "plan": plan, "procedure": procedure,
    "predict": predict, "select": select, "choose": choose,
    "translate": translate,
}
