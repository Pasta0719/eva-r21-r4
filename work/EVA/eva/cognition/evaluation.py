"""Private phase records and evidence-derived soak metrics. Not semantic pass labels."""
from __future__ import annotations

from collections import Counter
from statistics import fmean
from time import monotonic

from ..kernel import digest

from ..kernel import elapsed, now

TRACE_STAGES = ("scope", "retrieval", "reasoning", "action", "response")


class TurnTrace:
    def __init__(self, store, key):
        self.store, self.key = store, key
        self.rows = {}
        self.started = monotonic()

    def stage(self, name, status, **measurements):
        if name not in TRACE_STAGES:
            raise ValueError(name)
        self.rows[name] = {**self.rows.get(name, {}), "status": status, **measurements}

    def finish(self, *, failure=None):
        snapshot = {name: self.rows.get(name, {"status":"not_reached"}) for name in TRACE_STAGES}
        if failure:
            snapshot["response"] = {"status": "not_generated", "error_type": failure}
        snapshot["response"]["elapsed_ms"] = round((monotonic() - self.started) * 1000)
        self.store.put("dialogue_traces", self.key,
                       {"turn_id": self.key, "phases": snapshot, "at": now()})


def quality_snapshot(store, limit=300):
    """Aggregate actual available evidence; zero denominator is supplied explicitly."""
    event_count = store.db.execute("""
        SELECT count(*) as count
        FROM events WHERE json_extract(body, '$.status') = 'pending'
    """).fetchone()["count"]
    old = store.db.execute("""
        SELECT json_extract(body, '$.timestamp') AS at FROM events
        WHERE json_extract(body, '$.status') = 'pending'
        ORDER BY json_extract(body, '$.timestamp') ASC LIMIT 1
    """).fetchone()
    processed = [r for _,r in store.rows("events", limit, status="processed")]
    model_modes = Counter(r.get("semantic_status", "not_attempted") for r in processed)
    outcomes = [r for _,r in store.rows("history", limit)]
    topic_hits = Counter(key for row in outcomes for key in set(row.get("concept_ids", [])))
    role_counts = Counter()
    independently_grounded = 0
    references_seen = {}
    for event in processed:
        for item in event.get("cognitive_contributions", []):
            if item.get("suppressed"):
                continue
            role_counts[item.get("module","unknown")] += 1
            for key in set(item.get("evidence_ids", [])) - {event.get("id")}:
                if key not in references_seen:
                    references_seen[key] = any(store.get(t,key) is not None for t in
                                               ("events","episodes","knowledge_claims","research_sources","observed_documents","history"))
                if references_seen[key]:
                    independently_grounded += 1
                    break
    adopted = [row for _,row in store.rows("learning_results",limit,status="adopted")]
    scores = [row["holdout_score"] for row in adopted if type(row.get("holdout_score")) in (int,float)]
    learning_tasks = Counter(str(row.get("task") or "unknown") for row in adopted)
    notice_count = Counter()
    notices_by_finding = Counter()
    for _,row in store.rows("episodes",limit,kind="assistant",spontaneous=True):
        if not row.get("spontaneous"):
            continue
        info=row.get("provenance",{})
        thought=store.get("thoughts",info.get("thought",""),{})
        initial=(thought.get("triggering_event_ids") or [""])[0]
        event=store.get("events",initial,{})
        category=event.get("event_type","unknown")
        notice_count[category]+=1
        content=event.get("content",{})
        candidate_id=content.get("candidate")
        candidate=store.get("evolution_candidates",candidate_id,{}) if candidate_id else {}
        # Count repeated reports of the same skill target, even if the candidate
        # differs. For other notices, only exact repeated texts are measured.
        target = candidate.get("target_capability")
        notices_by_finding[digest([category,target or " ".join(str(row.get("text","")).split())])]+=1
    uses = Counter()
    for _, row in store.rows("episodes",limit,kind="skill_application"):
        provenance = row.get("provenance", {})
        if provenance.get("skill_id") and store.get("skills",provenance["skill_id"]):
            uses[provenance.get("usage_scope", "workspace")] += 1
    trace = [r for _,r in store.rows("dialogue_traces",limit)]
    responses = Counter(r["phases"]["response"]["status"] for r in trace)
    distinct_use = [row["selection_evidence"] for row in outcomes if
                    (row.get("selection_evidence") or {}).get("status") == "evaluated"]
    usage_outcomes = [r for r in outcomes if r.get("skill_application")]
    interest_items = [r for _,r in store.rows("interests",limit)]
    stages = Counter()
    for row in interest_items:
        stages.update({k:v for k,v in row.get("learning_counts",{}).items() if type(v) is int and v>=0})
    return {
        "pending_exact_count":event_count,
        "oldest_pending_seconds":round(max(0.,elapsed(old["at"])),3) if old else None,
        "processed_sample":len(processed),"semantic_paths":dict(model_modes),
        "contributions_by_role":dict(role_counts),"contributions_with_resolved_independent_evidence":independently_grounded,
        "activity_sample":len(outcomes),"named_topic_outcomes":sum(bool(row.get("concept_ids")) for row in outcomes),
        "topic_top_share":round(max(topic_hits.values())/sum(topic_hits.values()),4) if topic_hits else None,
        "mean_recorded_quality":round(fmean(row.get("quality",0.) for row in outcomes),4) if outcomes else None,
        "mean_information_gain":round(fmean(row.get("gain",0.) for row in outcomes),4) if outcomes else None,
        "learning_adopted_sample":len(scores),"learning_adopted_holdout_mean":round(fmean(scores),4) if scores else None,
        "recent_learning_stages":dict(stages),"recorded_skill_calls":dict(uses),
        "adopted_task_counts":dict(learning_tasks),
        "adopted_task_top_share": max(learning_tasks.values())/sum(learning_tasks.values()) if learning_tasks else None,
        "initiative_enabled": bool(store.get("operational","settings",{}).get("initiative")),
        "notice_kind_counts":dict(notice_count),
        "notices_repeated_target_or_text":sum(v-1 for v in notices_by_finding.values()),
        "activity_outcomes_with_skill_application":len(usage_outcomes),
        "policy_evaluations":len(distinct_use),
        "policy_choice_changes":sum(r.get("changed_choice") is True for r in distinct_use),
        "dialogue_scope_sample":len(trace),"dialogue_response_paths":dict(responses),
        "scope":"instrumented evidence indicators, not external semantic quality ratings",
    }
