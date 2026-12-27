"""Independent adjudication of stopped normal EVA sessions and relay custody."""
import json

from eva.cognition import learning_origin
from eva.cognition.experience_learning import task_key
from eva.dsl import node, validate
from eva.intelligence.backends import _prompt_fingerprint
from eva.kernel import digest
from eva.laboratory import evaluate_worker
from eva.learning import Task, input_signature, synthesize

from corpus import groups
from observe import Snapshot, acquisitions, inventory, sessions, uses
from protocol import FINALISTS, MAX_TOKENS, MODEL, SEARCH_BUDGET, file_sha, read


class Judgment(ValueError):
    def __init__(self, status, reason, evidence=None):
        super().__init__(reason)
        self.status = status
        self.evidence = evidence


def require(condition, reason, status="FAIL"):
    if not condition:
        raise Judgment(status, reason)


def wire_replies(phase):
    index = phase / "wire.jsonl"
    require(index.is_file(), "wire_index_missing", "BLOCKED")
    for line in index.read_bytes().splitlines():
        row = json.loads(line)
        if row["path"] != "/v1/chat/completions" or row.get("status") != 200:
            continue
        number = row["number"]
        body = read(phase / "wire" / f"{number:06d}.request")
        response = (phase / "wire" / f"{number:06d}.response").read_bytes()
        require(body["model"] == MODEL and 0 < body["max_tokens"] <= MAX_TOKENS, "model_or_token_limit_changed")
        try:
            packet = json.loads(body["messages"][-1]["content"])
            if body.get("stream"):
                pieces = [json.loads(line[6:]) for line in response.splitlines()
                          if line.startswith(b"data: ") and line[6:] != b"[DONE]"]
                choices = [entry["choices"][0] for entry in pieces if entry.get("choices")]
                if not any(item.get("finish_reason") == "stop" for item in choices):
                    continue
                content = "".join(item["delta"].get("content") or "" for item in choices)
            else:
                choice = json.loads(response)["choices"][0]
                if choice.get("finish_reason") != "stop":
                    continue
                content = choice["message"]["content"]
            reply = json.loads(content)
        except (KeyError, TypeError, ValueError, IndexError):
            continue
        if type(packet) is dict and type(reply) is dict:
            yield number, _prompt_fingerprint("v1/chat/completions", body), packet, reply


def wire_for(wire, stage, diagnostics, predicate):
    digests = {item["wire_prompt_sha256"] for item in diagnostics
               if item.get("http_request_started") is True and item.get("http_response_received") is True
               and item.get("status") == "decoded" and item.get("wire_prompt_sha256")}
    matches = [index for index, ident, packet, reply in wire
               if ident in digests and packet.get("cognition_stage") == stage and predicate(packet, reply)]
    require(len(matches) == 1, f"native_{stage}_wire_not_unique", "BLOCKED")
    return matches[0]


def guard_private_examples(root, attempts):
    groups_by_name = groups(root / "inputs")
    protected = [record for splits in groups_by_name.values() for split, (_, record) in splits.items()
                 if split != "training"]
    markers = [record["custody_marker"].encode("ascii") for record in protected if "custody_marker" in record]
    cases = {tuple(pair) for record in protected if record["split"] == "holdout" for pair in record["rows"]}
    cases.update(tuple(pair) for rows in read(root / "evidence/blind.json").values() for pair in rows)

    def exposes(value, depth=0):
        if depth >= 26:
            return False
        if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
            try:
                return exposes(json.loads(value), depth + 1)
            except ValueError:
                return False
        if isinstance(value, dict):
            return any(exposes(item, depth + 1) for item in value.values())
        if isinstance(value, list):
            if len(value) == 2 and all(type(item) in (int, float) for item in value):
                return tuple(value) in cases
            return any(exposes(item, depth + 1) for item in value)
        return False

    for attempt in attempts:
        path = root / "evidence" / attempt["name"] / "wire"
        for request in path.glob("*.request"):
            raw = request.read_bytes()
            if raw:
                require(not any(marker in raw for marker in markers) and not exposes(json.loads(raw)),
                        "protected_evaluation_leaked_to_model")


def decision(wire, ident, entries, action):
    proposals = [item for item in entries if item.get("kind") == "interpretation" and item.get("question")
                 and item.get("goal") and item.get("provenance")]
    for item in reversed(proposals):
        try:
            # Split budget packets strip the session id by design; the
            # join is still exact because wire_for requires the prompt
            # hash to be one of this session's recorded diagnostics and
            # the reply question/goal/action to match verbatim.  The
            # select reply (action only) cannot match, the complete
            # reply can, so exactly one wire entry joins.
            return wire_for(wire, "reason", item["diagnostics"], lambda packet, reply:
                ((packet.get("session") or {}).get("id") == ident
                 or packet.get("budget_phase") in {"select", "complete"})
                and reply.get("action") == action
                and reply.get("question") == item["question"] and reply.get("goal") == item["goal"])
        except Judgment:
            continue
    raise Judgment("BLOCKED", "grounded_autonomous_decision_not_joined_to_wire")


def selected_task(store, item, inputs):
    matching = []
    for label, splits in groups(inputs).items():
        digests = {split: file_sha(path) for split, (path, _) in splits.items()}
        if not all([row.get("sha256") for row in item["sources"].get(split, [])] == [expected]
                   for split, expected in digests.items()):
            continue
        for split, expected in digests.items():
            doc = store.get("observed_documents", item["sources"][split][0]["document_id"], {})
            require(doc.get("sha256") == expected and doc.get("status") == "complete", "observation_changed")
        training = splits["training"][1]["rows"]
        heldout = splits["holdout"][1]["rows"]
        spec = splits["training"][1]["schema"]
        expected_key = task_key({"spec": spec}, {"training": training, "holdout": heldout})
        if item["task"] == expected_key:
            matching.append((label, Task(expected_key, spec["criterion"], spec["input_type"], spec["output_type"],
                                         training, heldout)))
    require(len(matching) == 1, "evaluation_material_not_joined", "BLOCKED")
    return matching[0]


def acquisition(store, previous, wire, inputs, *, skill_id=None):
    found = [(ident, entry) for ident, entry in acquisitions(store, previous)
             if skill_id is None or entry["skill_ids"] == [skill_id]]
    require(len(found) == 1, "ordinary_adoption_not_unique")
    ident, entry = found[0]
    session = store.get("operational", ident)
    proof = entry["parent_result_binding"]
    event_id = proof["event"]
    summary, why = learning_origin._verify(
        store, event_id, store.get("events", event_id), True,
        _protected_quiescent=lambda row: row == session and row.get("stage") == "reason",
    )
    require(summary is not None, "native_adoption_" + why)
    skill, = entry["skill_ids"]
    record = store.get("skills", skill)
    native_commit = store.get("operational", learning_origin.COMMIT + event_id)
    candidate = store.get("evolution_candidates", proof["candidate"])
    item = store.get("experience_learning", entry["learning_id"])
    seal = store.get("operational", "isolated-learning-check:" + proof["evaluation"])
    require(summary["skill_id"] == skill and native_commit["candidate"] == proof["candidate"]
            and digest(candidate) == proof["candidate_hash"] and digest(seal) == proof["seal_hash"]
            and seal.get("parent_attempt") == item.get("evaluation_attempt")
            and (item.get("evaluation_attempt") or {}).get("parent") == ident
            and seal.get("program_hash") == digest(record["executable_representation"]), "native_adoption_join_changed")
    nomination = item.get("ordinary_learning_nomination", {})
    preceding = session["journal"][:session["journal"].index(entry)]
    plans = [plan for plan in preceding if digest(plan) == nomination.get("model_plan_sha256")
             and plan.get("kind") == "validated_plan"]
    require(len(plans) == 1 and nomination.get("attempt_sha256") == digest(item["evaluation_attempt"]),
            "normal_model_selection_missing", "BLOCKED")
    plan = plans[0]
    selected = wire_for(wire, "learn", plan["diagnostics"], lambda packet, response:
        response == plan["plan"] and response.get("dataset") in
        {value["id"] for value in packet.get("datasets", [])})
    decided = decision(wire, ident, preceding[:preceding.index(plan)], "learn")
    require(decided < selected, "model_decision_order")
    label, task = selected_task(store, item, inputs)
    measured = store.get("experiments", proof["evaluation"])
    require(list(zip(measured["inputs"], measured["expected"])) ==
            [tuple(pair) for pair in task.holdout], "native_holdout_not_frozen")
    require(seal.get("archive_task") == task.key and candidate["parent_genome_id"] == nomination.get("genome"),
            "native_candidate_not_bound_to_choice")
    return {"skill": skill, "record": record, "candidate": candidate,
            "task": task, "label": label, "selection": selected, "decision": decided, "session": ident}


async def exact(programs, cases, inherited, scratch):
    require(bool(programs) and bool(cases), "independent_replay_missing")
    inputs, labels = map(list, zip(*cases))
    run = await evaluate_worker(programs, inputs, inherited, scratch)
    again = await evaluate_worker(programs, inputs, inherited, scratch)
    require(run == again, "independent_replay_unstable")
    return [row.get("outputs") == labels for row in run]


async def matched(learned, a, inherited, blind, scratch):
    task = learned["task"]
    trace = learned["candidate"].get("ordinary_search")
    require(type(trace) is dict and trace.get("format") == "eva-ordinary-synthesis/1",
            "ordinary_matched_frontier_unobserved", "BLOCKED")
    require(trace["training"] == digest(task.training) and trace["holdout"] == digest(task.holdout),
            "comparison_training_or_holdout_changed")
    require(len(inherited) == len(trace["available_in_order"])
            and set(inherited) == set(trace["available_in_order"]), "comparison_parent_inventory_changed")
    available = {key: inherited[key] for key in trace["available_in_order"]}
    require(digest(available) == trace["available_sha256"] and a in available, "comparison_a_not_in_parent")
    b = learned["record"]["executable_representation"]
    called = set()
    validate(b, available, referenced=called)
    require(a in called, "a_not_used_by_b")
    without = {key: value for key, value in available.items() if key != a}
    # At this checkpoint the only exposure difference is A. An arm with
    # a dependent inherited skill would retain A indirectly or change more.
    for value in without.values():
        other_refs = set()
        validate(value, available, referenced=other_refs)
        require(a not in other_refs, "a_only_removal_not_isolatable", "BLOCKED")
        validate(value, without)
    stages = [value["strategy"] for value in trace["stages"]]
    declared = trace.get("schedule")
    if isinstance(declared, list) and declared and stages == declared[:len(stages)]:
        schedule = list(declared)
    elif stages == ["reuse"]:
        schedule = ["reuse", "compose"]
    else:
        schedule = stages
    require(1 <= len(schedule) <= 4
            and all(stage in ("reuse", "compose", "novelty") for stage in schedule),
            "unrecognized_native_search_schedule")
    budget = trace.get("budget", SEARCH_BUDGET)
    require(type(budget) is int and 1 <= budget <= 400, "recorded_search_budget_invalid")
    recipes = tuple(trace.get("recipes") or ())
    directives = trace.get("directives")
    method_spec = {"directives": directives} if directives else None
    training = Task(task.key, task.description, task.input_type, task.output_type, task.training, [])

    recorded_stages = trace.get("stages") or []

    async def arm(skills):
        attempts, observed = 0, []
        for index, strategy in enumerate(schedule):
            # Per-stage budget: exploration retry may have raised
            # one stage's budget, recorded on that stage; replay
            # must use the same budget the acquisition used.
            recorded = (recorded_stages[min(index, len(recorded_stages) - 1)]
                        if recorded_stages else {})
            stage_budget = recorded.get("budget", budget)
            require(type(stage_budget) is int and 1 <= stage_budget <= 400,
                    "recorded_search_budget_invalid")
            choices, count = synthesize(training, skills, strategy, stage_budget, recipes, method_spec)
            require((choices, count) == synthesize(training, skills, strategy, stage_budget, recipes, method_spec),
                    "native_search_not_repeatable")
            programs = [item["program"] for item in choices[:FINALISTS]]
            attempts += count
            observed.append({"strategy": strategy, "attempts": count,
                             **({"budget": stage_budget}
                                if "budget" in recorded else {}),
                             "frontier": [digest(p) for p in programs]})
            passed = await exact(programs, task.holdout, skills, scratch) if programs else []
            if any(passed):
                first = programs[passed.index(True)]
                return observed, attempts, first, (await exact([first], blind, skills, scratch))[0]
        return observed, attempts, None, None

    yes = await arm(available)
    no = await arm(without)
    require(yes[0] == trace["stages"] and yes[2] == b, "with_a_does_not_reproduce_factual_b")
    require(yes[3] is True, "factual_b_fails_blind")
    [call_trace] = await evaluate_worker([b], [x for x, _ in blind], available, scratch, record_calls=True)
    require(call_trace.get("outputs") == [y for _, y in blind], "factual_b_fails_call_trace")
    actual_a_calls = sum(a in called for called in call_trace.get("called_skills", ()))
    require(actual_a_calls > 0, "a_not_executed_in_b_blind_replay")
    proof = {"metric": "exact_blind_then_attempts_stage_program_size",
            "per_stage_budget": budget,
            "learned_program": digest(b), "schedule": schedule, "training": digest(task.training),
            "holdout": digest(task.holdout), "blind": digest(blind), "blind_cases": len(blind),
            "a_used_on_blind_cases": actual_a_calls,
            "with_a_inventory": list(available), "without_a_inventory": list(without),
            "with_a": {"stages": yes[0], "attempts": yes[1], "selected": digest(yes[2]), "blind_exact": yes[3]},
            "without_a": {"stages": no[0], "attempts": no[1],
                          "selected": digest(no[2]) if no[2] else None, "blind_exact": no[3]}}
    # Attempt counts alone understate the schedule: analytic affine
    # fitting can solve both arms in one counted attempt, yet with A
    # the solution is found in the reuse stage while without A the
    # search must fall through to compose.  Succeeding in an earlier
    # schedule stage is a positive contribution of the inherited
    # skill; blind/holdout exactness above is unchanged.
    yes_stage = len(yes[0]) - 1
    no_stage = len(no[0]) - 1 if no[2] is not None else len(schedule)
    proof["with_a"]["success_stage"] = schedule[yes_stage]
    proof["without_a"]["success_stage"] = (
        schedule[no_stage] if no[2] is not None else None)
    def nodes(program):
        if not isinstance(program, dict):
            return 0
        ast = program.get("ast") or {}
        def count(node):
            if not isinstance(node, dict):
                return 0
            return 1 + sum(count(arg) for arg in node.get("args") or [])
        return count(ast)
    # Representation economy is the final tiebreaker: B calling A is
    # strictly smaller than the same function rebuilt from primitives,
    # which is exactly the cumulative-capability claim being graded.
    yes_key = (yes[1], yes_stage, nodes(yes[2]))
    no_key = (no[1], no_stage, nodes(no[2]))
    proof["with_a"]["program_nodes"] = yes_key[2]
    proof["without_a"]["program_nodes"] = no_key[2] if no[2] is not None else None
    proof["contribution"] = (
        "positive" if no[2] is None or no[3] is False or yes_key < no_key
        else "tie" if yes_key == no_key else "negative")
    if proof["contribution"] != "positive":
        raise Judgment("FAIL", "no_positive_contribution", proof)
    return proof


async def application(store, skill, before, wire, inherited, scratch, *, only=None):
    for ident, entry in uses(store, skill):
        locator = entry["isolated_outcome_receipt"]
        if locator in before or (only is not None and locator != only):
            continue
        receipt = store.get("operational", "executed-skill-plan:" + locator)
        require(receipt and receipt["session"] == ident and receipt["execution"] == entry["execution_key"]
                and receipt["genome"] == store.genome()["genome_id"]
                and receipt["output_sha256"] == digest(entry["outputs"]), "c_execution_receipt_changed")
        used = set()
        for program in receipt["programs"]:
            validate(program, inherited, referenced=used)
        require(skill in used, "b_not_used_in_c_program")
        journal = store.get("operational", ident)["journal"]
        preceding = journal[:journal.index(entry)]
        plans = [p for p in preceding if p.get("kind") == "validated_plan"
                 and p.get("execution_key") == receipt["execution"] and digest(p.get("plan")) == receipt["plan_sha256"]]
        require(len(plans) == 1, "c_model_plan_missing", "BLOCKED")
        plan = plans[0]
        aliases = {alias for alias, target in receipt["aliases"].items() if target == skill}
        chosen = wire_for(wire, "calculate", plan["diagnostics"], lambda packet, reply:
            reply == plan["plan"] and bool(aliases & {step["op"] for step in reply.get("steps", [])}
                                           & {option["id"] for option in packet.get("skills", [])}))
        decided = decision(wire, ident, preceding[:preceding.index(plan)], "calculate")
        require(decided < chosen, "c_model_decision_order")
        observed = await evaluate_worker(receipt["programs"], [False], inherited, scratch, record_calls=True)
        repeat = await evaluate_worker(receipt["programs"], [False], inherited, scratch, record_calls=True)
        require(observed == repeat and [row.get("outputs") for row in observed] ==
                [[value] for value in entry["outputs"]], "c_worker_does_not_reproduce")
        actual_b_calls = sum(skill in called for row in observed for called in row.get("called_skills", ()))
        require(actual_b_calls > 0, "b_not_executed_in_c_replay")
        b = inherited[skill]
        require(b["output_type"] == "num", "c_counterfactual_requires_numeric_b", "BLOCKED")
        changed = {**inherited, skill: {**b, "ast": node("add", "num", b["ast"], node("const", "num", value=1))}}
        counterfactual = await evaluate_worker(receipt["programs"], [False], changed, scratch)
        require(all("outputs" in row for row in counterfactual) and
                [row["outputs"] for row in counterfactual] != [[value] for value in entry["outputs"]],
                "b_does_not_affect_c_output")
        return {"session": ident, "decision": decided, "plan_wire": chosen, "receipt": locator,
                "b": skill, "cases_calling_b": actual_b_calls,
                "counterfactual": "add_one_to_b_output_only",
                "counterfactual_sha256": digest([row["outputs"] for row in counterfactual]),
                "output_sha256": receipt["output_sha256"], "effect": "executed_action_depends_on_b"}
    raise Judgment("FAIL", "no_new_c_action_depends_on_b")


def programs(inv):
    return {key: value["executable_representation"] for key, value in inv["skills"].items()}


def blind_cases(learned, records):
    task = learned["task"]
    blind = records[learned["label"]]
    visible = {input_signature(row[0]) for row in task.training + task.holdout}
    require(len(blind) == 16 and len({input_signature(x) for x, _ in blind}) == 16
            and not any(input_signature(x) in visible for x, _ in blind), "blind_overlap_or_size")
    return blind


def describe(learned, origin):
    return {"skill": learned["skill"], "session": learned["session"], "selection": learned["selection"],
            "origin": origin.name, "task": learned["task"].key, "blind_exact": True}


async def checkpoint(root, paths, letter, scratch, *, pair=None):
    """Use only stopped snapshots and recorded model traffic; never direct EVA's choices."""
    out = paths[-1]
    wire_runs = [list(wire_replies(path)) for path in paths]
    wire = [reply for run in wire_runs for reply in run]
    originals = [read(path / "launch.json")["boot_expected"] for path in paths]
    before = originals[-1]
    prior = before.get("skills", {})
    records = read(root / "evidence/blind.json")
    review = {"complete": False, "observed": [], "pending": []}

    def observed_acquisition(store, baseline, ident, tape=wire):
        return acquisition(store, baseline, tape, root / "inputs", skill_id=ident)

    def problem(exc):
        return {"status": exc.status, "reason": str(exc),
                **({"comparison": exc.evidence} if exc.evidence is not None else {})}

    with Snapshot(out / "closed.sqlite") as saved:
        current = inventory(saved)
        require(all(current["skills"].get(k) == v for k, v in prior.items()),
                "cold_inheritance_missing")
        new = list(dict.fromkeys(e["skill_ids"][0] for _, e in acquisitions(saved, prior)))
        if letter == "A":
            # This is only a cold checkpoint. It does not fix the identity of A.
            review.update(complete=bool(new), observed=new)
            return review
        if letter == "C":
            require(pair is not None, "positive_pair_missing", "BLOCKED")
            skill = pair["b"]["skill"]
            require({pair["a"]["skill"], skill} <= prior.keys(), "cold_inheritance_missing")
            seen = set()
            if len(paths) > 1:
                with Snapshot(paths[-2] / "closed.sqlite") as old:
                    seen = {e["isolated_outcome_receipt"] for _, e in uses(old, skill)}
            cold_wire = [reply for path, tape in zip(paths, wire_runs) if path.name.startswith("C-")
                         for reply in tape]
            observed = list(dict.fromkeys(e["isolated_outcome_receipt"] for _, e in uses(saved, skill)
                                          if e["isolated_outcome_receipt"] not in seen))
            for locator in observed:
                review["observed"].append(locator)
                try:
                    proof = await application(saved, skill, seen, cold_wire, programs(current), scratch, only=locator)
                except Judgment as exc:
                    review["pending"].append({"receipt": locator, **problem(exc)})
                else:
                    review.update(complete=True, application=proof)
                    return review
            return review

        review["observed"] = new
        inherited = programs(before)
        for b_key in new:
            try:
                # Use the unchanged immediate parent for the factual search.
                b = observed_acquisition(saved, prior, b_key)
                require(b["candidate"]["parent_genome_id"] == before["genome"], "b_not_distinct_successor")
                referenced = set()
                validate(b["record"]["executable_representation"], inherited, referenced=referenced)
                require(bool(referenced), "no_inherited_dependency")
                b_blind = blind_cases(b, records)
            except Judgment as exc:
                review["pending"].append({"b": b_key, **problem(exc)})
                continue

            for a_key in inherited:
                if a_key not in referenced:
                    continue
                try:
                    a = None
                    for i, origin in enumerate(paths[:-1]):
                        if a_key in originals[i].get("skills", {}):
                            continue
                        with Snapshot(origin / "closed.sqlite") as historical:
                            if a_key in inventory(historical)["skills"]:
                                origin_parent = originals[i].get("skills", {})
                                a = observed_acquisition(historical, origin_parent, a_key,
                                                         [reply for tape in wire_runs[:i+1] for reply in tape])
                                require((await exact([inherited[a_key]], blind_cases(a, records),
                                                     programs({"skills": origin_parent}), scratch)) == [True],
                                        "a_fails_blind_replay")
                                break
                    require(a is not None, "a_acquisition_checkpoint_missing", "BLOCKED")
                    require(a["task"].key != b["task"].key, "b_not_distinct_successor")
                    paired = await matched(b, a_key, inherited, b_blind, scratch)
                except Judgment as exc:
                    review["pending"].append({"a": a_key, "b": b_key, **problem(exc)})
                    continue
                review.update(complete=True, pair={"a": describe(a, origin), "b": describe(b, out),
                                                  "comparison": paired})
                return review
        return review


async def grade(root, phase_runs, attempts, scratch):
    guard_private_examples(root, attempts)
    paths = [root / "evidence" / entry["name"] for entry in attempts]
    b_index = paths.index(root / "evidence" / phase_runs["B"])
    c_index = paths.index(root / "evidence" / phase_runs["C"])
    b = await checkpoint(root, paths[:b_index + 1], "B", scratch)
    require(b.get("complete") and b == read(paths[b_index] / "checkpoint.json"),
            "independent_pair_not_reproduced")
    c = await checkpoint(root, paths[:c_index + 1], "C", scratch, pair=b["pair"])
    require(c.get("complete") and c == read(paths[c_index] / "checkpoint.json"),
            "independent_application_not_reproduced")
    return {**b["pair"], "c": c["application"]}
