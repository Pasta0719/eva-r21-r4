from __future__ import annotations

import copy
from dataclasses import asdict
from statistics import fmean

import numpy as np

from ..interest_record import normalize_interest, fraction
from ..kernel import PRINCIPLE, CognitiveEvent, ThoughtCandidate, digest, elapsed, now, uid, unit
from ..learning import policy_value, policy_sample
from ..memory import Knowledge, operational_notice, search, similarity, vector
from .continuity import foreign_prose
from .advancement import equivalent, merge_records, register_progress
from .semantic import PERSPECTIVES, normalized, valid_label

ROUTES = {
    "observation": ["Association", "Curiosity", "Prediction", "Planning"],
    "numeric_observation": ["Association", "Learning", "Planning"],
    "knowledge": ["Association", "Learning", "Criticism", "Planning"],
    "contradiction": ["Criticism", "Curiosity", "Planning"],
    "prediction_error": ["Prediction", "Reflection", "Imagination"],
    "dialogue": ["Association", "Curiosity", "Reflection", "Planning"],
    "learning_result": ["Learning", "Metacognition", "Reflection", "Curiosity", "Planning"],
    "research_result": ["Association", "Criticism", "Imagination", "Planning"],
    "experiment_result": ["Reflection", "Metacognition"],
    "ability_gap": ["Learning", "Planning", "Metacognition"],
    "emotion_change": ["Reflection"],
    "recall": ["Association", "Imagination"],
    "stagnation": ["Metacognition", "Imagination", "Curiosity"],
    "idle": ["Reflection", "Metacognition"],
    "capability_discovered": ["Association", "Curiosity", "Planning", "Metacognition"],
    "research_followup": ["Association", "Curiosity", "Criticism", "Imagination", "Planning"],
    "activity_result": ["Reflection", "Imagination", "Planning", "Metacognition"],
}
MODULES = frozenset(name for sequence in ROUTES.values() for name in sequence)
ACTIVITIES = {"thought", "consolidate", "research", "hypothesis", "learn", "experiment", "self_evaluate",
              "improve", "dialogue", "wait", "revisit"}


class Thompson:
    """Bayesian linear contextual bandit with one normal posterior per activity."""
    dimensions = 12

    def __init__(self, store, seed=None):
        self.store = store
        self.random = np.random.default_rng(seed)

    def state(self, kind):
        state = self.store.get("learning_policies", "thompson:" + kind)
        if state:
            return np.asarray(state["precision"]), np.asarray(state["response"]), state["count"]
        return np.eye(self.dimensions) * 4., np.zeros(self.dimensions), 0

    def choose(self, pool, *, shared_draw=False, route_probes=None):
        posteriors={}
        def rank(pair):
            candidate, features = pair
            kind=candidate["proposed_activity"]
            if shared_draw and kind in posteriors:
                sampled_weights,samples=posteriors[kind]
            else:
                precision,response,samples=self.state(kind)
                covariance=np.linalg.inv(precision)
                sampled_weights=self.random.multivariate_normal(covariance @ response,covariance * .12)
                if shared_draw:
                    posteriors[kind]=(sampled_weights,samples)
            sampled = float(sampled_weights @ features)
            explore = .1 / (1 + samples)
            base = sampled + candidate.get("_priority_without_policy", candidate["priority"]) + explore
            actual = sampled + candidate["priority"] + explore
            return actual, base
        # Use identical candidate order, sampled weights and scores in both arms.
        scored = [(rank(pair), pair) for pair in pool]
        # Resolve exact score ties by estimated cost in both arms. Keep the
        # original draw order and the stable ordering of equal-cost candidates.
        scored.sort(key=lambda row:row[1][0].get("estimated_cost",0.))
        _, chosen = max(scored, key=lambda row: row[0][0])
        _, fallback = max(scored, key=lambda row: row[0][1])
        item = chosen[0]
        # Read the scores already used by the policy; observation does not rerank.
        from ..observation_feed import publish, watching
        if watching(self.store):
            if shared_draw and route_probes and any(route_probes.values()):
                from .route_rank_probe import observation
                entry=observation(scored,item["id"],route_probes,store=self.store)
                publish(self.store,"route_rank_comparison",**entry)
            for (actual_score, baseline_score), (candidate, _) in sorted(
                    scored, key=lambda record: -record[0][0])[:8]:
                publish(self.store, "activity_ranked", task=candidate["proposed_activity"],
                        thought_id=candidate["id"], score=actual_score,
                        baseline_score=baseline_score, selected=candidate["id"] == item["id"])
            publish(self.store, "activity_selected", task=item["proposed_activity"],
                    thought_id=item["id"], reason="highest_sampled_score")
        if item.get("specialist_deltas"):
            def winner_without(roles):
                return max(scored, key=lambda row: row[0][0] - sum(
                    row[1][0].get("specialist_deltas", {}).get(role, 0.) for role in roles))[1][0]["id"]
            roles = item["specialist_deltas"]
            without = winner_without(roles)
            item["specialist_comparison"] = {
                "chosen": item["id"], "without_all": without, "changed_choice": without != item["id"],
                "without_role": {role: winner_without((role,)) for role in roles},
                "scope": "same_candidates_same_draw", "activity_outcomes": "not_measured",
            }
        trace = item.get("_policy_sample")
        if trace and trace["skill_id"]:
            measured = any(c.get("_policy_sample", {}).get("status") == "evaluated" for _, (c, _) in scored)
            item["selection_evidence"] = {**trace, "candidate_count": len(scored),
                "evaluated_count": sum(c.get("_policy_sample", {}).get("status") == "evaluated" for _, (c, _) in scored),
                "candidate_without_policy": fallback[0]["id"],
                "candidate_without_kind": fallback[0]["proposed_activity"],
                "changed_choice": (fallback[0]["id"] != item["id"]) if measured else None,
                "score_delta": item.get("_policy_delta", 0.),
                "outcome_comparison": "not_measured"}
        for _, (candidate, _) in scored:
            candidate.pop("_policy_sample", None)
            candidate.pop("_policy_delta", None)
            candidate.pop("_priority_without_policy", None)
        return chosen

    def update(self, kind, features, reward):
        precision, response, count = self.state(kind)
        precision += np.outer(features, features)
        response += features * unit(reward)
        self.store.put("learning_policies", "thompson:" + kind, {
            "precision": precision.tolist(), "response": response.tolist(), "count": count + 1,
        })


class Workspace:
    def __init__(self, store):
        self.store = store
        self.knowledge = Knowledge(store)
        self.bandit = Thompson(store)

    def observe(self, text, source="human", *, kind="observation", metadata=None, key=None):
        provenance = {"source": source, **(metadata or {})}
        with self.store.transaction():
            if key and self.store.get("events", key):
                return key
            memory = self.store.episode(kind, text, provenance, key=key)
            event = CognitiveEvent(source, kind, {"text": text}, relevance=.7, provenance=provenance,
                                   related_memory_ids=[memory])
            if key:
                event.id = key
            return self.store.emit(event)

    def routes(self, event):
        kind = event["event_type"]
        configured = self.store.genome()["cognitive_graph"].get(kind, ROUTES.get(kind, ["Association", "Planning"]))
        additional = {
            "research_result": ["Curiosity", "Reflection", "Metacognition"],
            "idle": ["Curiosity", "Imagination", "Planning"] if event.get("related_memory_ids") else [],
            "observation": ["Imagination"] if event["uncertainty"] >= .55 else [],
        }
        return list(dict.fromkeys([*configured, *additional.get(kind, [])]))

    def process(self, event, frame=None, contributions=()):
        content, kind = event["content"], event["event_type"]
        text = str(content.get("text", ""))[:12000]
        with self.store.transaction():
            direct = [key for key in event["related_concept_ids"]
                      if valid_label(self.store.get("concepts", key, {}).get("name", ""))]
            direct += self._integrate_concepts(event, frame)
            if not direct and frame is None and kind in {"observation", "dialogue"} and valid_label(text):
                # A short observation can be recalled as a whole when semantic inference is unavailable.
                direct = [self.knowledge.concept(normalized(text))]
            direct = list(dict.fromkeys(direct))[:12]
            related = [key for key in self.knowledge.activate(direct)
                       if valid_label(self.store.get("concepts", key, {}).get("name", ""))] if direct else []
            personality = self.store.get("personality_states", "current")
            emotion = self.store.get("emotion_states", "current")
            state = self.store.get("operational", "workspace")
            memories = search(self.store, text, self.store.genome()["memory_processing_policy"]["max_recall"])
            memories = [memory for memory in memories if memory["id"] not in event["related_memory_ids"]]
            event["related_memory_ids"] = list(dict.fromkeys([*event["related_memory_ids"], *(m["id"] for m in memories)]))
            event["related_concept_ids"] = related
            if frame is not None and "self_generation" in frame:
                event["self_generation_at_deliberation"] = frame["self_generation"]
            questions = state.get("unresolved_questions", [])
            new_questions = [content.get("question"), *(row["question"] for row in contributions if not row.get("suppressed"))]
            known = {normalized(row["question"]).casefold() for row in questions}
            for question in new_questions:
                if question and not foreign_prose(question) and normalized(question).casefold() not in known:
                    questions.append({"event_id": event["id"], "concept_ids": direct[:5], "question": question[:180]})
                    known.add(normalized(question).casefold())
            shared = [{**row, "event_id": event["id"], "concept_ids": direct[:5]} for row in contributions]
            state.update(attention=related[:5], recent_event=event["id"], recalled_ids=[m["id"] for m in memories],
                         unresolved_questions=questions[-25:],
                         contributions=([*state.get("contributions", []), *shared])[-32:])
            self.store.put("operational", "workspace", state)
            self._interest(event, direct, emotion)
            if event.get("source") == "research" and kind == "research_result":
                # GUI-initiated research also enters the same evidence ledger.
                register_progress(self.store, {"concept_ids":direct, "proposed_activity":"research"},
                    {"sources":content.get("source_ids",[]),"knowledge_ids":content.get("knowledge_ids",[]),
                     "understanding_pairs":content.get("understanding_pairs",[])}, observation_only=True)
            edge = self.routes(event)
            candidates = []
            maker = lambda module, label, activity, gain, progress, cost: ThoughtCandidate(
                module, [event["id"]], related[:5], label[:600], activity, gain, progress, cost,
                event["uncertainty"], event["novelty"], digest([text[:500], related[:5], content.get("claim_ids")]))
            if frame is None:
                for name in edge:
                    candidates.extend(self._think(name, event, text, memories, direct, personality, emotion, maker))
            else:
                candidates = self._integrate_thoughts(event, direct, edge, contributions, maker)
                for name in ("Prediction", "Learning"):
                    if name in edge:
                        candidates.extend(self._think(name, event, text, memories, direct, personality, emotion, maker))
                event["semantic_model"] = frame["model"]
                event["cognitive_contributions"] = shared
            linked_goals = list(dict.fromkeys(goal_id for candidate in candidates for goal_id in candidate.goal_ids))
            if linked_goals:
                for question in state["unresolved_questions"]:
                    if question["event_id"] == event["id"]:
                        question["goal_ids"] = linked_goals[:4]
                self.store.put("operational", "workspace", state)
            for candidate in candidates:
                if not candidate.contributions:
                    candidate.private = bool(candidate.private or event.get("provenance",{}).get("private"))
                    if not candidate.evidence_ids:
                        candidate.evidence_ids = list(dict.fromkeys([
                            *content.get("result_evidence_ids",[]),*content.get("claim_ids",[]),
                            *(key for key in event["related_memory_ids"][:4] if
                              (row:=self.store.get("episodes",key,{})) and not operational_notice(row)
                              and row.get("kind") not in {"assistant","fault","policy_selection"})]))[:6]
                self.store.put("thoughts", candidate.id, asdict(candidate))
            event["status"] = "processed"
            self.store.put("events", event["id"], event)
            return candidates

    def _integrate_concepts(self, event, frame):
        data = event["content"]
        concepts = [*data.get("semantic_concepts", []), *((frame or {}).get("concepts", []))]
        known = set((frame or {}).get("known", []))
        resolved = {}
        for entry in concepts[:12]:
            name = normalized(entry["name"])
            if not valid_label(name) or foreign_prose(name):
                continue
            same = normalized(entry.get("same_as", ""))
            label = same if same in known else name
            key = self.knowledge.semantic_concept(label, entry.get("meaning", ""), alias=name, model=(frame or {}).get("model"))
            resolved[name.casefold()] = resolved[label.casefold()] = key
        for edge in [*data.get("semantic_relations", []), *((frame or {}).get("relations", []))][:12]:
            a, b = (resolved.get(normalized(edge[name]).casefold()) for name in ("source", "target"))
            if a and b:
                self.knowledge.connect(a, b, edge["kind"], .57, event["confidence"], {
                    "event_id": event["id"], "source_id": edge.get("source_id"), "evidence": edge["quote"],
                })
        return list(dict.fromkeys(resolved.values()))

    def _integrate_thoughts(self, event, concepts, roles, contributions, make):
        content = event["content"]
        goal_ids = [key for key in content.get("goal_ids", []) if self.store.get("goals", key)]
        planner = next((row for row in contributions if row["module"] == "Planning" and
                        not row.get("suppressed") and row["goal"]["description"].strip() and row["goal"]["criterion"].strip()), None)
        if planner and concepts and event["event_type"] not in {"learning_result", "experiment_result", "ability_gap"}:
            goal = self._goal(event, "", concepts, proposal=planner["goal"], evidence=planner["evidence_ids"],
                              parent_ids=goal_ids, private=planner["private"])
            goal_ids = list(dict.fromkeys([goal, *goal_ids]))
        candidates = []
        for row in contributions:
            module, action = row["module"], row["action"]
            if row.get("suppressed") or module not in roles or module not in PERSPECTIVES or action not in ACTIVITIES:
                continue
            idea = normalized(row["idea"])
            combined = next((item for item in candidates if item.proposed_activity == action and
                             similarity(vector(item.hypothesis), vector(idea)) >= .83), None)
            if combined:
                combined.contributions.append(row)
                combined.evidence_ids = list(dict.fromkeys([*combined.evidence_ids, *row["evidence_ids"]]))
                continue
            quality = row.get("evaluation", {})
            new_ids = set(quality.get("new_evidence_ids", [])) - {event["id"]}
            gain = unit(.24 + .11 * len(new_ids) + .07 * quality.get("independent_evidence", 0))
            progress = .24 + .12 * bool(goal_ids) + .07 * bool(quality.get("followup"))
            candidate = make(module, idea, action, gain, progress, .30)
            candidate.novelty = unit(.25 + .23 * len(new_ids) + .15 * bool(quality.get("followup")))
            candidate.question = normalized(row["question"])
            candidate.search_query = normalized(row["query"])
            candidate.goal_ids = goal_ids
            candidate.evidence_ids = row["evidence_ids"]
            candidate.contributions = [row]
            candidate.private = row["private"]
            if row["skill_id"] and row["skill_input"]:
                candidate.skill_request = {"id": row["skill_id"], "input": row["skill_input"]}
            candidate.grounding = digest([candidate.concept_ids, candidate.evidence_ids, candidate.question])
            candidates.append(candidate)
        share = next((row for row in contributions if row["module"] in {"Reflection","Criticism"}
                      and not row.get("suppressed") and len(set(row["evidence_ids"])) >= 2), None)
        if (share and event["event_type"] in {"research_result", "learning_result"}
                and (content.get("decisive") or content.get("conflicting") or content.get("gain", 0) >= .25)):
            candidate = make(share["module"], share["idea"], "dialogue", .40, .16, .22)
            candidate.contributions = [share]
            candidate.evidence_ids = share["evidence_ids"]
            candidate.private = share["private"]
            candidates.append(candidate)
        return candidates

    def _think(self, name, event, text, memories, concepts, personality, emotion, make):
        kind = event["event_type"]
        names = [self.store.get("concepts", key)["name"] for key in concepts]
        anchor = "・".join(names[:4]) or text[:100] or "稼働履歴"
        match name:
            case "Association" if memories and concepts:
                yield make(name, f"{anchor} と先行経験の関係: {memories[0]['text'][:100]}", "consolidate", .64, .2, .13)
            case "Curiosity" if concepts and event["uncertainty"] >= .4:
                if event["provenance"].get("private"):
                    yield make(name, f"{anchor} の未解決点について関連記憶を比較する", "consolidate", .5, .3, .19)
                else:
                    yield make(name, f"{anchor} の未解決点について独立した根拠を比較する", "research", .75, .40, .52)
            case "Criticism":
                claims = event["content"].get("claim_ids", [])
                if claims or kind == "contradiction":
                    yield make(name, f"{anchor} の主張 {len(claims)} 件で出典と比較条件を照合する", "self_evaluate", .71, .32, .19)
            case "Reflection" if event["content"].get("result_evidence_ids") or (
                    kind in {"experiment_result", "learning_result"} and (event["content"].get("candidate") or event["related_memory_ids"])):
                yield make(name, f"{anchor} に関連する活動結果と現在の判断を見直す", "self_evaluate", .33, .36, .12)
            case "Imagination" if len(names) >= 2:
                yield make(name, f"{names[0]} は {names[1]} の理解に使えるか", "hypothesis", .55, .29, .18)
            case "Planning":
                if concepts:
                    goal_id = self._goal(event, anchor, concepts)
                    candidate = make(name, f"{anchor} の既知情報と不足情報を整理する", "thought", .4, .27, .15)
                    candidate.goal_ids = [goal_id]
                    yield candidate
                if kind in {"research_result", "learning_result"} and emotion["social_interest"] >= .45:
                    if kind == "learning_result" and event["content"].get("candidate"):
                        candidate = make(name, text[:180], "dialogue", .52, .35, .23)
                        candidate.evidence_ids = [event["content"]["candidate"]]
                        yield candidate
            case "Learning" if event["content"].get("result_evidence_ids") or event["content"].get("claim_ids"):
                yield make(name, f"{anchor} の結果を現行能力と照合する", "learn", .42, .47, .24)
            case "Prediction" if concepts:
                hypothesis = (f"{anchor} の実測値と継承能力の予測を比較する" if event["content"].get("measurements")
                              else f"{anchor} の類似観測の再出現を予測する")
                yield make(name, hypothesis, "thought", .38, .34, .09)

    def _interest(self, event, related, emotion):
        gain = unit(float(event["content"].get("gain", event["novelty"] * event["confidence"] * .5)))
        decay_hours = self.store.genome()["interest_policy"]["decay_hours"]
        for key in related[:5]:
            item = normalize_interest(key, self.store.get("interests", key))
            progress = fraction(item["learning_progress"], 0.)
            estimate = fraction(event.get("uncertainty"))
            scoring_uncertainty = estimate if estimate is not None else 0.
            decayed = fraction(item["strength"], .22) * (.5 ** (elapsed(item["last_activity"]) / (3600 * decay_hours)))
            increase = .12 * gain + .08 * scoring_uncertainty + .07 * progress + .03 * emotion["curiosity"]
            increase = .35 * policy_value(self.store, "policy:interest_gain", [
                gain, scoring_uncertainty, progress, emotion["curiosity"], decayed, fraction(item["stagnation_score"],0.),
            ], increase / .35)
            if estimate is not None:
                item.update(uncertainty=estimate, uncertainty_status="event_estimate",
                            uncertainty_event_id=event.get("id"))
            item.update(strength=unit(decayed * .84 + increase), recent_information_gain=gain, last_activity=now())
            self.store.put("interests", key, item)

    def _goal(self, event, anchor, keys, *, proposal=None, evidence=(), parent_ids=(), private=False):
        primary = keys[0]
        private = bool(private or event.get("provenance", {}).get("private"))
        description = normalized(proposal["description"])[:180] if proposal else f"{anchor} の根拠と応用を確認する"
        probe={"description":description,"criterion":proposal["criterion"] if proposal else "","private":private}
        same=[(candidate_id,g) for candidate_id,g in self.store.rows("goals",120)
                 if not g.get("merged_into") and (g.get("focus") in keys or
                 equivalent(g,probe)) and bool(g.get("private",True))==private
                 and g["status"]!="abandoned" and equivalent(g,probe)]
        same.sort(key=lambda pair:(pair[1].get("created_at",""),pair[0]))
        prior=same[0] if same else None
        if prior:
            for k,g in same[1:]:
                try:self._merge_goal(prior[0],k)
                except ValueError:continue
            prior=(prior[0],self.store.get("goals",prior[0]))
        goal_id, item = prior or (uid(), {"focus": primary, "description": description,
            "originating_events": [], "related_interests": keys[:4], "progress": 0., "dependencies": [],
            "status": "candidate", "created_at": now(), "private": private})
        item["id"] = goal_id
        item["originating_events"] = list(dict.fromkeys([*item["originating_events"], event["id"]]))
        item.update(uncertainty=event["uncertainty"], expected_value=unit(.35 + .5 * event["relevance"]), updated_at=now())
        if proposal:
            item.update(criterion=item.get("criterion") or normalized(proposal["criterion"])[:180], private=private,
                        planning_evidence_ids=list(dict.fromkeys([*item.get("planning_evidence_ids", []), *evidence]))[-24:])
            if prior is None and parent_ids:
                item["parent_goal_ids"] = [key for key in parent_ids if key != goal_id][:4]
        if item["status"] == "candidate" and (proposal or len(item["originating_events"]) > 1):
            item["status"] = "active"
        self.store.put("goals", goal_id, item)
        return goal_id

    def _canonical_goal(self, key):
        seen=set()
        for _ in range(32):
            if key in seen:return None
            seen.add(key)
            row=self.store.get("goals",key,{})
            if not row.get("merged_into"):return key
            key=row["merged_into"]
        return None

    def _merge_goal(self,key,other_id):
        goal=self.store.get("goals",key,{})
        other=self.store.get("goals",other_id,{})
        if (not goal or not other or key==other_id or other.get("merged_into")
                or bool(goal.get("private",True))!=bool(other.get("private",True))
                or key in other.get("dependencies",[])):
            raise ValueError("統合相手、公開範囲または依存関係が無効です")
        merge_records(goal,other)
        self.store.put("goals",key,goal); self.store.put("goals",other_id,other)
        state=self.store.get("operational","workspace")
        for q in state.get("unresolved_questions",[]):
            if other_id in q.get("goal_ids",[]):
                q["goal_ids"]=list(dict.fromkeys(key if x==other_id else x for x in q["goal_ids"]))
        self.store.put("operational","workspace",state)
        return goal

    def reconcile_goals(self):
        # Every goal, not a newest-100 window: older duplicates and
        # stale held goals fell out of the window and accumulated
        # (1059 hold/review goals, 2026-12-27).  Pairwise comparison
        # is bucketed by focus/signature so the full scan stays cheap.
        import json as _json
        records=[]
        for key,body_text in self.store.db.execute(
                "SELECT id,body FROM goals").fetchall():
            try:
                goal=_json.loads(body_text)
            except (TypeError,ValueError):
                continue
            if isinstance(goal,dict) and not goal.get("merged_into") \
                    and goal.get("status")!="abandoned":
                records.append((key,goal))
        records.sort(key=lambda pair:(pair[1].get("created_at",""),pair[0]))
        from .advancement import signature
        buckets={}
        for key,goal in records:
            private=bool(goal.get("private",True))
            buckets.setdefault((private,"focus",goal.get("focus")),[]).append((key,goal))
            buckets.setdefault((private,"sig",signature(goal.get("description",""))),[]).append((key,goal))
        gone=set()
        with self.store.transaction():
            for bucket in buckets.values():
                for i,(a,first) in enumerate(bucket):
                    if a in gone:continue
                    for b,other in bucket[i+1:]:
                        if b in gone or not equivalent(first,other):continue
                        try:self._merge_goal(a,b)
                        except ValueError:continue
                        gone.add(b)
        self._sweep_stale_goals(records,gone)
        return len(gone)

    def _sweep_stale_goals(self,records,gone=()):
        """Held goals untouched for 30 days with no open session end.

        hold/review is a parked pool, not a terminal state: without
        an exit it only grows.  Abandoning keeps the record and the
        reason; a later event on the same focus mints a fresh goal.
        """
        from datetime import datetime,timezone
        moment=datetime.now(timezone.utc)
        open_goal_ids=set()
        try:
            for (goal_id,) in self.store.db.execute(
                    "SELECT json_extract(body,'$.goal_id') FROM operational "
                    "WHERE json_extract(body,'$.kind')='cognition_session' "
                    "AND json_extract(body,'$.state') IN "
                    "('ready','paused','waiting','waiting_for_human')"):
                if goal_id:open_goal_ids.add(goal_id)
        except Exception:
            pass
        counts={"hold":0,"review":0,"candidate":0,"abandoned":0,
                "oldest_held_days":None}
        with self.store.transaction():
            for key,goal in records:
                if key in gone:continue
                status=goal.get("status")
                if status not in ("hold","review","candidate"):continue
                counts[status]+=1
                stamp=goal.get("updated_at") or goal.get("created_at")
                try:
                    at=datetime.fromisoformat(str(stamp).replace("Z","+00:00"))
                    if at.tzinfo is None:at=at.replace(tzinfo=timezone.utc)
                except (TypeError,ValueError):
                    continue
                age_days=(moment-at).total_seconds()/86400
                if counts["oldest_held_days"] is None or \
                        age_days>counts["oldest_held_days"]:
                    counts["oldest_held_days"]=round(age_days,1)
                if age_days>30 and key not in open_goal_ids:
                    current=self.store.get("goals",key,{})
                    if current.get("status")!=status:continue
                    self.store.put("goals",key,{**current,
                        "status":"abandoned","reason":"stale_goal_sweep",
                        "updated_at":now()})
                    counts["abandoned"]+=1
        self._goal_sweep_counts=counts
        return counts

    def _goal_feedback(self, item, gain, quality, details):
        for key in dict.fromkeys(self._canonical_goal(k) for k in item.get("goal_ids", [])):
            if key is None:continue
            goal = self.store.get("goals", key)
            if not goal or goal["status"] in {"abandoned", "achieved"}:
                continue
            credited = set(goal.get("result_evidence_ids", []))
            result = set(details.get("result_evidence_ids", [])) - credited
            if item["id"] in goal.get("activity_ids", []):
                continue
            detail = {"thought_id": item["id"], "result_ids": sorted(result), "gain": gain, "quality": quality,
                      "at": now(), "error": bool(details.get("error")), "conflicting": bool(details.get("conflicting"))}
            failures = goal.get("consecutive_unproductive", 0)
            advanced = bool(result and gain >= .10 and quality >= .45)
            prior_progress = goal["progress"]
            if details.get("conflicting"):
                status = "review"
            elif advanced:
                progress = min(.98, prior_progress + (.15 + .5 * gain) * quality)
                achieved = details.get("criterion_verified") and details.get("decisive", False)
                goal["progress"] = 1. if achieved else progress
                status = "achieved" if achieved else "active"
            else:
                status = "abandoned" if failures >= 5 and goal["status"] in {"hold", "review"} else (
                    "hold" if failures >= 2 else "review" if details.get("error") else goal["status"])
            goal.update(status=status, updated_at=now(),
                        consecutive_unproductive=0 if advanced else failures + 1,
                        activity_ids=([*goal.get("activity_ids", []), item["id"]]),
                        result_evidence_ids=sorted(credited | (result if advanced else set())),
                        outcomes=([*goal.get("outcomes", []), detail]))
            self.store.put("goals", key, goal)
            if status == "achieved":
                state = self.store.get("operational", "workspace")
                for question in state.get("unresolved_questions", []):
                    if key in question.get("goal_ids", []):
                        question["resolved_at"] = goal["updated_at"]
                self.store.put("operational", "workspace", state)

    def change_goal(self, key, action, description=None, other_id=None):
        with self.store.transaction():
            goal = self.store.get("goals", key)
            if not goal:
                raise ValueError("目的が見つかりません")
            if action in {"candidate", "active", "hold", "review", "abandoned", "achieved"}:
                goal["status"] = action
            elif action == "split" and description:
                child = uid()
                self.store.put("goals", child, {**copy.deepcopy(goal), "id": child, "description": description,
                    "status": "candidate", "progress": 0., "dependencies": [], "created_at": now(), "updated_at": now()})
                goal["dependencies"] = list(dict.fromkeys([*goal["dependencies"], child]))
                goal["status"] = "review"
            elif action == "merge" and other_id and other_id != key:
                goal = self._merge_goal(key, other_id)
            else:
                raise ValueError("目的操作が無効です")
            if description and action != "split":
                goal["description"] = description
            goal["updated_at"] = now()
            self.store.put("goals", key, goal)

    def duplicate(self, candidate):
        relevant = self.store.rows("history", 60)
        embedding = vector(candidate["hypothesis"])
        space = self.store.get("operational", "embedding_resume", {}).get("space")
        current = self.store.get("embeddings", digest([candidate["id"], space])) if space else None
        duplicates = []
        for _, row in relevant:
            semantic = self.store.get("embeddings", digest([row.get("thought_id"), space])) if current else None
            overlap = (similarity(current["vector"], semantic["vector"]) if semantic else
                       similarity(embedding, row.get("vector", [])))
            if row.get("grounding") == candidate["grounding"]:
                duplicates.append(overlap)
            elif row.get("gain", 0) < .25:
                duplicates.append(.65 * overlap)
        return max(duplicates, default=0.)

    def features(self, candidate, emotion, duplicate):
        interests = [self.store.get("interests", key) for key in candidate["concept_ids"]]
        interests = [interest for interest in interests if interest]
        history = self.store.rows("history", 12, kind=candidate["proposed_activity"])
        kind = candidate["proposed_activity"]
        alignment = 0. if self.store.identity()["principle"] != PRINCIPLE else (
            .85 if kind in {"learn", "research", "dialogue", "self_evaluate"} else .65)
        return np.asarray([
            1., candidate["expected_learning_progress"], candidate["expected_information_gain"],
            max((fraction(item["strength"],.2) for item in interests), default=.2), candidate["novelty"], alignment,
            candidate["estimated_cost"], fmean([row["reward"] for _, row in history] or [.45]), duplicate,
            max((fraction(item["stagnation_score"],0.) for item in interests), default=0.),
            emotion["curiosity"], emotion["social_interest"] if kind == "dialogue" else emotion["perceived_control"],
        ])

    def mark_selection(self, item, reason, *, state=None, score=None):
        row={**item,"decision":reason}
        if state:
            row["status"]=state
        if score is None:
            row["priority"]=None
        else:
            row["priority"]=float(score)
        self.store.put("thoughts",item["id"],row)

    def choose(self, allowed, *, blocked=None, executable=None):
        blocked=blocked or {}
        emotion = self.store.get("emotion_states", "current")
        pool = []
        recent = self.store.rows("history", 8)
        novelty_work = {"thought", "hypothesis", "consolidate", "research", "self_evaluate"}
        pending=set()
        compared={k for _,row in self.store.rows("history", 24)
                  for k in row.get("result_evidence_ids", []) + row.get("input_evidence_ids", [])}
        for _, item in self.store.rows("thoughts", 500, status="candidate"):
            kind = item["proposed_activity"]
            triggers = item.get("triggering_event_ids", [])
            origins=[self.store.get("events",key,{}) for key in triggers]
            if triggers and all(operational_notice(row) for row in origins):
                self.mark_selection(item,"operational_origin",state="deferred")
                continue
            if item.get("activity_route"):  # Scheduled in the evidence lane; never run an ordinary fallback.
                continue
            origin=next((o for o in origins if o),{})
            task=item.get("task_key") or origin.get("content",{}).get("task")
            evidence=item.get("evidence_ids",[])
            if kind in {"experiment","improve"} and not task:
                self.mark_selection(item,"unbound_experiment",state="deferred")
                continue
            if (kind in {"self_evaluate","revisit","learn","consolidate"} and not evidence
                    and not item.get("concept_ids") and not task):
                self.mark_selection(item,"missing_grounding",state="deferred")
                continue
            if kind in novelty_work and (foreign_prose(item["hypothesis"]) or foreign_prose(item.get("question", ""))):
                self.mark_selection(item,"unsupported_language",state="deferred")
                continue
            if kind == "research" and (item.get("private") or any(o.get("provenance",{}).get("private") for o in origins)):
                self.mark_selection(item,"local_only_evidence",state="deferred")
                continue
            if executable and (reason:=executable(item,task)):
                self.mark_selection(item,reason,state="deferred")
                continue
            if kind not in allowed:
                self.mark_selection(item,blocked.get(kind,"activity_unavailable"))
                continue
            item["goal_ids"] = list(dict.fromkeys(k for old in item.get("goal_ids", []) if (k:=self._canonical_goal(old))))
            attached = [self.store.get("goals", key, {}) for key in item.get("goal_ids", [])]
            if attached and all(goal.get("status") in {"achieved", "abandoned"} for goal in attached):
                self.mark_selection(item,"goal_closed",state="deferred")
                continue
            signature=(kind,normalized(item.get("question") or item["hypothesis"]).casefold(),tuple(sorted(set(evidence))),task,
                       None if evidence else item.get("grounding"))
            if signature in pending:
                self.mark_selection(item,"duplicate_pending",state="deferred")
                continue
            pending.add(signature)
            duplicate = self.duplicate(item)
            if duplicate >= .90 and not set(evidence) - compared:
                self.mark_selection(item,"already_checked_no_new_evidence",state="deferred")
                continue
            features = self.features(item, emotion, duplicate)
            focus = set(item["concept_ids"])
            goal_focus = set(item.get("goal_ids", []))
            bias = fmean(bool(focus.intersection(row.get("concept_ids", [])) or
                              goal_focus.intersection(row.get("goal_ids", []))) for _, row in recent) if recent else 0.
            interest_drive = emotion["social_interest"] - .5 if kind == "dialogue" else emotion["curiosity"] - .5
            expected, policy = policy_sample(self.store, "policy:activity_rank", features.tolist(), .5)
            item["_policy_sample"] = policy
            item["_policy_delta"] = .15 * (expected - .5)
            item["_priority_without_policy"] = float(.20 * features[2] + .16 * features[3] + .14 * features[5] -
                                     .32 * duplicate - .13 * bias + .25 * interest_drive)
            item["priority"] = item["_priority_without_policy"] + item["_policy_delta"]
            # Method exhaustion changes expected yield, not which topics are permitted.
            interest_rows=[self.store.get("interests",k,{}) for k in focus]
            stalls=max((r.get("method_attempts",{}).get(kind,0) for r in interest_rows),default=0)
            learned=max((fraction(r.get("last_measured_progress"),0.) for r in interest_rows),default=0.)
            questions=self.store.get("operational","workspace",{}).get("unresolved_questions",[])
            unresolved=any(not q.get("resolved_at") and
                           (goal_focus.intersection(q.get("goal_ids", [])) or focus.intersection(q.get("concept_ids", [])))
                           for q in questions)
            adjustment = .18 * learned + .09 * bool(unresolved) - min(.46,.095*stalls)
            if kind=="research" and stalls>=3 and evidence and not set(evidence)-compared:
                # Keep research possible, but favor a changed method over a
                # fourth attempt on the exact same body of evidence.
                adjustment-=.18
            item["_priority_without_policy"] += adjustment
            item["priority"] += adjustment
            clean={k:v for k,v in item.items() if not k.startswith("_policy") and k!="_priority_without_policy"}
            self.mark_selection(clean,"ranked_not_selected",score=item["priority"])
            pool.append((item,features))
        if not pool:
            return None
        # A queued, executable post-stall review supersedes a blind retry of
        # the exact same query on the same evidence, not other research.
        # Keep the retry candidate for subsequent consideration.
        checks={(tuple(sorted(i.get("goal_ids",[]))),tuple(sorted(i.get("triggering_event_ids",[]))),
                 i["method_review_for"],tuple(sorted(set(i.get("evidence_ids",[])))))
                for i,_ in pool if i.get("method_review_for") and i["proposed_activity"]=="self_evaluate"}
        remaining=[]
        for item,features in pool:
            witness=(tuple(sorted(item.get("goal_ids",[]))),tuple(sorted(item.get("triggering_event_ids",[]))),
                     normalized(item.get("search_query") or item.get("question") or item["hypothesis"]).casefold(),
                     tuple(sorted(set(item.get("evidence_ids",[])))))
            if item["proposed_activity"]=="research" and witness in checks:
                self.mark_selection({k:v for k,v in item.items() if not k.startswith("_policy") and
                                     k!="_priority_without_policy"}, "same_input_method_review_pending",
                                    score=item["priority"])
            else:
                remaining.append((item,features))
        picked,features=self.bandit.choose(remaining)
        picked["decision"]="selected"
        self.mark_selection({k:v for k,v in picked.items() if not k.startswith("_policy")
                             and k!="_priority_without_policy"},"selected",score=picked["priority"])
        return picked,features

    def finish(self, item, features, *, gain, quality, cost, **details):
        kind = item["proposed_activity"]
        reward = unit(.51 * quality + .49 * gain - min(.2, cost / 90))
        with self.store.transaction():
            self.bandit.update(kind, features, reward)
            item["status"] = "done"
            item["decision"] = "execution_error" if details.get("error") else "executed"
            active = self.store.get("operational", "workspace")
            active.update(last_activity=now(), current=None)
            self.store.put("operational", "workspace", active)
            self._goal_feedback(item, gain, quality, details)
            progress = (register_progress(self.store,item,details) if kind in
                        {"research","consolidate","learn","self_evaluate","experiment","improve","revisit"} else {})
            if kind=="research" and progress and not any(progress.values()) and not details.get("error"):
                streak=max((self.store.get("interests",c,{}).get("method_attempts",{}).get("research",0)
                            for c in progress),default=0)
                if streak==3:
                    alt=ThoughtCandidate("Metacognition", item["triggering_event_ids"], item["concept_ids"],
                        "同じ問いを繰り返す前に、出典と比較条件の違いを点検する。","self_evaluate",
                        .52,.45,.15,.5,.75,grounding=digest(["review-method",item["id"]]))
                    alt.goal_ids=item.get("goal_ids",[])
                    alt.evidence_ids=list(dict.fromkeys(details.get("result_evidence_ids",[])+item.get("evidence_ids",[])))
                    alt.private=True
                    self.store.put("thoughts",alt.id,{**asdict(alt),"method_review_for":
                        normalized(item.get("search_query") or item.get("question") or item["hypothesis"]).casefold()})
            n=self.store.get("operational","outcome_count",{}).get("count")
            if n is None:n=len(self.store.rows("history",64))
            self.store.put("operational","outcome_count",{"count":n+1})
            origin = next((event for key in item["triggering_event_ids"] if (event:=self.store.get("events",key))),{})
            history_id=uid()
            self.store.put("history", history_id, {
                "kind": kind, "cohort": origin.get("event_type", kind), "gain": gain,
                "quality": quality, "reward": reward, "cost": cost, "duplicate": float(features[8]),
                "hypothesis": item["hypothesis"], "vector": vector(item["hypothesis"]).tolist(), "thought_id": item["id"],
                "grounding": item["grounding"], "concept_ids": item["concept_ids"],
                "features": features.tolist(), "timestamp": now(), "origin_event_id": origin.get("id"),
                "selection_id": item.get("selection_id"), "selection_evidence": item.get("selection_evidence"),
                "learning_progress_evidence": progress, "input_evidence_ids": item.get("evidence_ids", []), "goal_ids": item.get("goal_ids", []), "private": item.get("private", True), **details,
            })
            item["outcome_id"]=history_id
            self.store.put("thoughts",item["id"],item)
        return reward
