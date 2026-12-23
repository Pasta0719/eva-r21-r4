"""Mechanism operations for general (non-taste) evaluation tasks.

The independent side renders an unseen synthetic world as free-text prose
(sentences, not label=value rows) and computes the correct answer from
the planted structure.  These operations are the learner-side mechanism:
parse the prose and compute the checkable answer lines.  Which facts
hold, which plan reaches the goal, and so on are computed from the
input, never supplied.  The operator-side oracle in
work/operator/daily_material_author.py recomputes every answer with a
separate implementation and the two must agree before material exists.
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


def _facts(value):
    """[(doc_index, entity, attr, value)] from prose documents."""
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
    if condition is None:
        return ["条件が無い"]
    attrs = {}
    for _index, entity, attr, val in _facts(value):
        attrs.setdefault(entity, {})[attr] = val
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
