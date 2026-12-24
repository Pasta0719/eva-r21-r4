"""Independent Qt window over EVA's existing state and a bounded runtime stream."""
from __future__ import annotations

from collections import deque
from datetime import datetime
import json
import math
import time
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QBrush, QPen, QPainter
from PySide6.QtWidgets import (QCheckBox, QGraphicsScene, QGraphicsView,
    QHBoxLayout, QLabel, QMainWindow, QPushButton, QPlainTextEdit, QSlider,
    QSplitter, QTabWidget, QVBoxLayout, QWidget)

from .. import observation_feed as feed
from ..kernel import now
from ..memory import TABLES
from .playback_authority import references, reproject, revision_token, telemetry


def _bounded(value, depth=0):
    # The observer does not mirror arbitrary-sized persisted payloads.
    if isinstance(value, str):
        return value[:800] + ("［表示省略］" if len(value) > 800 else "")
    if isinstance(value, dict):
        if depth >= 3:
            return "［詳細表示の範囲外］"
        return {str(key)[:120]: _bounded(item, depth+1)
                for key, item in list(value.items())[:16]}
    if isinstance(value, (list, tuple)):
        if depth >= 3:
            return "［詳細表示の範囲外］"
        return [_bounded(item, depth+1) for item in value[:16]]
    return value


def _pick(row, *keys):
    if not isinstance(row, dict):
        return {}
    return {key: _bounded(row[key]) for key in keys if key in row}


def _dict(value):
    return value if isinstance(value, dict) else {}


def _list(value):
    return value if isinstance(value, list) else []


def _resolution_view(key, row):
    # Flatten the audit trail before capping display depth, otherwise filename
    # and line coordinates inside result -> search -> retrieved are hidden.
    view={"id":key, **_pick(row,"at","origin_id","question","hypothesis","state","gap","missing","methods","selected",
                             "selection_reason","reason","result","model","reference_ids","experience_ids","elapsed_s",
                             "execution_failed_after")}
    row = _dict(row)
    def searched(s):
        s = _dict(s)
        return {**_pick(s,"query","missing","targets","documents_examined","document_windows_examined",
                           "truncated","matches","memory_ids","explicit_not_observed","omitted_matching_windows"),
                "retrieved":[_pick(r,"document_id","file","line","end_line","chunk_id","sha256")
                             for r in _list(s.get("retrieved"))[:3]],
                "known_without_usable_excerpt":[_pick(r,"name","document_id","reason")
                                               for r in _list(s.get("known_without_usable_excerpt"))[:12]]}
    rounds=[]
    for entry in _list(row.get("executions"))[:2]:
        entry = _dict(entry)
        result=_dict(entry.get("result"))
        proposal=_dict(entry.get("proposal"))
        item={**_pick(entry,"request_id","model","executed","execution_started","next_reason"),
              "proposed":_pick(proposal,"method","gap","missing","why","review_refs"),
              "observed":_pick(result,"status","reason","scope","outputs","information_gain","remaining_gap",
                                "learning_id","steps"),
              "sources":[_pick(r,"document_id","file","line","end_line","chunk_id","sha256")
                         for r in _list(result.get("source_refs"))[:5]]}
        if result.get("search"):
            item["search"]=searched(result["search"])
        if result.get("feedback"):
            item["feedback"]=_pick(result["feedback"],"knowledge_status","hypothesis_assessment","scope",
                                   "provisional_revision","next_question","next_question_status")
        rounds.append(item)
    view["executions"]=rounds
    view["interpretations"]=[_pick(r,"assessment","interpretation","quote","gap","scope","model","ref","citation_match","semantic_status")
                             for r in row.get("interpretations",[])[-2:]]
    view.update(_pick(row,"reading_outcome","reading_gap","blocked_phase"))
    view["reasoning_phases"]={key:{"completed":"value" in phase,"execution_rejection":phase.get("execution_rejection"),
          "attempts":[{**_pick(a,"attempt","disposition","source_ids","omitted_source_ids","sent_origins","proposed_reading"),
                       "diagnostics":[_pick(d,"input_estimate","input_budget","context_length","max_tokens",
                                           "prompt_tokens","completion_tokens","finish_reason","length_cause","ms","error")
                                      for d in _list(_dict(a).get("diagnostics"))[:2]]}
                       for a in _list(_dict(phase).get("calls"))[:2]]}
          for key,phase in _dict(row.get("phase_progress")).items()}

    view["prompt_budget_attempts"]=[
        {**_pick(a,"stage","source_ids","omitted_source_ids","proposed_method","sent_origins"),
         "diagnostics":[_pick(d,"model","error","context_length","max_tokens","input_budget",
                             "input_estimate_before","input_estimate","input_parts","input_parts_before",
                             "omitted_units","prompt_tokens","completion_tokens","finish_reason","adjustment")
                        for d in _list(_dict(a).get("diagnostics"))[:4]]}
        for a in _list(row.get("prompt_budget_attempts"))[:2]]

    view["referenced_evidence"]=[_pick(r,"document_id","file","line","end_line","chunk_id","sha256")
                                 for r in row.get("provided_refs",[])[:5]]
    if row.get("resumed_search"):
        view["resumed_search"]=searched(row["resumed_search"])
    return view


def _records(store, table, n, keys, *, admissible=None):
    return [{"id": row_id, **_pick(row, *keys)} for row_id, row in store.rows(table, n)
            if isinstance(row, dict) and (admissible is None or admissible(row))]


def runtime_state(app):
    """Read the scheduler on its own event loop; do not open a feed or prompt."""
    router = getattr(app, "router", None)
    if router is None:
        return {"running": [], "queue_depth": None}
    observed = getattr(router, "observer_active", {})
    jobs = getattr(router, "jobs", {})
    running = []
    for key, request in list(getattr(router, "running_requests", {}).items())[:16]:
        job = jobs.get(key)
        if job is not None and job.done():
            continue
        metadata = observed.get(key, {}) or {}
        running.append({"request_id": key, "task": request.task_type,
                        "stage": metadata.get("stage", "processing"),
                        **_pick(metadata, "model", "backend", "queue_ms", "endpoint_wait_ms",
                                "phase", "status", "reason")})
    queue = getattr(router, "queue", None)
    pending = getattr(queue, "_queue", None)
    # asyncio.PriorityQueue retains cancelled futures until dispatch; those
    # requests do not count as waiting. Fall back to count only for other queues.
    if pending is not None:
        waiting = [{"request_id": req.request_id, "task": req.task_type, "stage": "queued"}
                   for _priority, _order, req, future, _handler in pending if not future.done()]
        depth = len(waiting)
        waiting = waiting[:16]
    else:
        depth, waiting = (queue.qsize() if queue is not None else None), []
    return {"running": running, "waiting": waiting, "queue_depth": depth}


def _runtime_label(state):
    running = state.get("running", [])
    queued = state.get("queue_depth")
    stages = {row.get("stage") for row in running}
    if "provider" in stages:
        prefix = f"モデル推論中 {sum(row.get('stage') == 'provider' for row in running)}件"
    elif stages & {"endpoint_wait", "backend_wait"}:
        prefix = "推論先の空き待ち"
    elif running:
        prefix = f"推論要求を処理中 {len(running)}件"
    elif queued:
        prefix = "推論要求は待機中"
    elif queued is None:
        prefix = "推論状態を取得中"
    else:
        prefix = "実行中の推論なし"
    return prefix + (f"｜待機 {queued}件" if queued else "")


def _overlay_inference(state, events, sampled_at):
    running = {row["request_id"]: row for row in state.get("running", [])}
    waiting = {row["request_id"]: row for row in state.get("waiting", [])}
    depth = state.get("queue_depth")
    for stamp, kind, row in events:
        if sampled_at and stamp <= sampled_at:
            continue
        key = row.get("request_id")
        if not key or not kind.startswith("inference_"):
            continue
        if kind == "inference_queued":
            waiting[key] = {"request_id": key, "task": row.get("task"), "stage": "queued"}
            depth = row.get("queue_depth", len(waiting))
        elif kind in {"inference_started", "inference_endpoint_wait"}:
            was_queued = waiting.pop(key, None)
            if was_queued:
                depth = max(0, (depth or len(waiting)+1)-1)
            running[key] = {**row, "stage": "provider" if kind == "inference_started" else "endpoint_wait"}
        elif kind == "inference_preempted":
            running.pop(key, None)
            if key not in waiting:
                waiting[key] = {"request_id": key, "task": row.get("task"), "stage": "queued"}
                depth = (depth or 0) + 1
        elif kind in {"inference_finished", "inference_cancelled"}:
            if waiting.pop(key, None):
                depth = max(0, (depth or len(waiting)+1)-1)
            if row.get("adjustment") and kind == "inference_finished":
                running[key] = {**row, "stage": "planning"}
            else:
                running.pop(key, None)
    return {"running": list(running.values()), "waiting": list(waiting.values()), "queue_depth": depth}


def _pipeline_report(pipeline):
    state_labels = {
        "queued": "未検討・待機", "reviewing": "資料を検討中", "retry": "再試行待ち",
        "reviewed": "検討済み", "failed": "失敗", "suppressed": "除外",
        "candidate": "次の活動の候補", "planning": "方法の選択中",
        "awaiting_evidence": "根拠不足・保留", "checking": "根拠を検証中",
        "waiting_model": "推論先を待機",
    }
    reasons = {
        "no_new_evidence": "新しい根拠がなく、既存の検討と重複",
        "repeats_observation": "問いが観測内容の言い換えにとどまる",
        "missing_indexed_chunks": "索引に参照可能な断片がない",
        "source_quote_not_found": "提示された引用が資料の対象範囲に見つからない",
        "summary_not_tied_to_quote": "要約と引用の結びつきを確認できない",
        "relation_quote_not_found": "照合先の引用が資料の対象範囲に見つからない",
        "relation_not_tied_to_quotes": "関連付けを両方の引用から裏付けられない",
        "no_local_model": "利用できるローカル推論先がない",
        "invalid_structure": "出力が必要な形式に合わない",
    }
    pipeline = _dict(pipeline)
    reviews = [r for r in _list(pipeline.get("reviews")) if isinstance(r, dict)]
    threads = [r for r in _list(pipeline.get("threads")) if isinstance(r, dict)]
    experience = [r for r in _list(pipeline.get("experience")) if isinstance(r, dict)]
    state_labels.update(diagnosing="不足の種類を検討中", classified="不足の種類を記録", evaluating="隔離実験・未知例を評価中",
                        adopted="能力を獲得", replaying="合格した能力で元活動の操作を再実行中", applied="元活動の操作に適用（効果は未測定）",
                        interrupted="実験中断", rejected="実験・採用を見送り")
    reasons.update(missing_holdout="独立評価用の観測資料が不足", missing_training="学習用の観測資料が不足",
                   missing_replay="元活動を再確認する未採点入力が不足",
                   no_grounded_compatible_dataset="課題に紐づく型付きの観測例がない",
                   overlapping_or_duplicate_inputs="学習・評価・再適用の入力が重複",
                   already_covered_by_inherited_skill="既に継承済みの能力が評価例を満たすため、新能力としては採用しない",
                   holdout_or_regression_failed="独立評価または既存能力の回帰条件を満たさない",
                   isolated_DSL_holdout="学習例だけで組み立て、別資料の評価例を隔離実行",
                   replayed_origin_operation_unverified="元の問いに処理結果を戻した（実際の効果は未測定）")
    if not reviews and not threads and not experience:
        return "資料の検討・次の活動について、保存された記録はまだありません。"
    chunks = ["表示は保存済みの実記録です。仮説・照合結果は確定知識とは区別します。"]
    for label, records in (("資料の検討", reviews), ("次の活動", threads), ("経験からの能力獲得", experience)):
        if not records:
            continue
        chunks.append(f"【{label}】")
        for row in records:
            state = row.get("state", "未記録")
            detail = row.get("reason")
            heading = (row.get("filename") or row.get("question") or row.get("document_id")
                       or row.get("id") or "記録")
            text = f"{state_labels.get(state,state)} ・ {heading}"
            if isinstance(detail, str) and detail:
                text += "\n判断理由： " + reasons.get(detail, detail)
            elif detail:
                text += "\n判断理由は詳細記録を参照"
            details = {key: row[key] for key in ("decision_ledger", "question", "hypothesis", "refs",
                       "selected_method", "criterion", "result", "sources") if key in row}
            details.update(row)
            if row.get("projection") == "partitioned_status_only":
                text += "\n独立評価用の資料・例・再適用結果は表示せず、処理状態と集計値を示します。"
            if label == "経験からの能力獲得" and row.get("gap"):
                labels = {"information":"情報不足","knowledge":"知識・統合の不足","capability":"能力不足","unclear":"判定保留"}
                text += "\n不足の種類： " + labels.get(row["gap"], row["gap"])
            chunks.append(text + "\n" + _format(details, limit=6500))
    return "\n\n".join(chunks)


def _graph_context(store,keys):
    links = []
    concept_history = []
    if keys:
        placeholders = ",".join("?" for _ in keys)
        rows = store.db.execute(
            f"""SELECT id, body FROM relations
            WHERE json_extract(body,'$.source_id') IN ({placeholders})
            AND json_extract(body,'$.target_id') IN ({placeholders})
            ORDER BY updated DESC, id LIMIT 80""", (*keys, *keys))
        for hit in rows:
            try:
                row = json.loads(hit["body"])
            except (TypeError, ValueError):
                continue
            if not isinstance(row, dict):
                continue
            links.append({"id": hit["id"], **_pick(row, "source_id", "target_id",
                        "relation_type", "strength", "confidence", "provenance")})
        # Read only a recent bounded window. These are documented associations,
        # not a claim to know the first time a concept was acquired.
        for event_id, row in store.rows("events", 36):
            if not isinstance(row, dict):
                continue
            ids = {x for x in _list(row.get("related_concept_ids"))
                   if isinstance(x, str)} & set(keys)
            if ids:
                concept_history.append({"id": event_id, "concept_ids": sorted(ids),
                    **_pick(row, "timestamp", "event_type", "source", "related_memory_ids", "provenance")})
    return links,concept_history


def sample(app):
    """Bind the GUI scope and its projection to one local store snapshot.

    One legacy/malformed record must not stop the whole observation:
    a failed sample returns a minimal frame carrying the error, and the
    next sample retries from current state.
    """
    from ..perception.gui_authority import gui_memory_revision
    with app.store.transaction():
        try:
            frame = _sample(app)
        except Exception as exc:
            frame = {"captured_at": now(), "inference": runtime_state(app),
                     "observation_pipeline": {"reviews": [], "threads": [],
                                              "experience": []},
                     "concepts": [], "relations": [], "concept_history": [],
                     "context": {"autonomy_state": "unknown", "session": None,
                                 "attention": [], "event": {}, "active": {},
                                 "memories": [], "questions": [],
                                 "contributions": []},
                     "experience_access": [], "activities": {}, "growth": {},
                     "emotion": {},
                     "sample_error": f"{type(exc).__name__}: {exc}"[:300]}
        frame["gui_memory_revision"] = gui_memory_revision(app.store)
        return frame


def _sample(app):
    store = app.store
    from ..perception.file_access import ReadDenied
    from ..perception.gui_authority import GUIProjection
    projection=GUIProjection(store)
    lineage=projection.lineage
    state = _dict(projection.displayed_workspace(
        _dict(store.get("operational", "workspace", {}))))
    settings = getattr(app, "settings", {})
    workers = [name for name, task in getattr(app, "workers", {}).items() if not task.done()]
    autonomy_state = ("paused" if settings.get("background_enabled") is False else
                      "running" if workers or state.get("current") else
                      "idle" if settings.get("background_enabled") is True else "unknown")
    thought_keys = ("origin_module", "proposed_activity", "hypothesis", "question", "status",
                    "concept_ids", "grounding", "triggering_event_ids", "evidence_ids",
                    "expected_information_gain", "expected_learning_progress",
                    "priority", "_priority_without_policy", "_policy_delta", "selection_evidence",
                    "decision", "activity_route", "origin_id", "outcome_id", "result_state")
    active_key = state.get("current")
    active = (projection.get("thoughts",active_key) or {}) if isinstance(active_key,str) else {}
    keys = list(dict.fromkeys(
        [x for x in _list(state.get("attention"))[:12] if isinstance(x, str)]
        + [x for x in _list(active.get("concept_ids"))[:12] if isinstance(x, str)]))[:16]
    event_key = state.get("recent_event")
    event = store.get("events", event_key, {}) if event_key else {}
    if not lineage.allows(event):
        event={}
        event_key=None
    frames = [r for r in _list(state.get("contributions")) if isinstance(r, dict)]
    links,concept_history = _graph_context(store,keys)
    memory_ids = list(dict.fromkeys(
        [x for x in _list(state.get("recalled_ids"))[:10] if isinstance(x, str)]
        + [x for x in _list(_dict(event).get("related_memory_ids"))[:12] if isinstance(x, str)]
        + [x for x in _list(active.get("evidence_ids"))[:8] if isinstance(x, str)]))[:20]
    memories = []
    for key in memory_ids:
        for table in ("episodes", "knowledge_claims", "document_chunks", "observed_documents"):
            if table == "document_chunks":
                # A direct chunk pointer carries the owning stored document's
                # ID; an independently allowed alias is not this pointer.
                owner, _, serial = key.rpartition(":") if isinstance(key,str) else ("","","")
                if not owner or len(serial)!=8 or not serial.isascii() or not serial.isdigit():
                    continue
                if not store.db.execute("SELECT 1 FROM document_chunks WHERE id=?", (key,)).fetchone():
                    continue
                try:
                    projection.require_document(owner)
                except ReadDenied:
                    break
                row = store.get(table,key)
            elif table == "observed_documents":
                # A monitor label does not need the raw document at all.
                if not isinstance(key,str) or not store.db.execute(
                        "SELECT 1 FROM observed_documents WHERE id=?", (key,)).fetchone():
                    continue
                try:
                    row = projection.require_document(key)
                except ReadDenied:
                    break
            else:
                row = store.get(table,key)
            if row:
                if table!="observed_documents" and not lineage.allows(row):
                    break
                memories.append({"id": key, "table": table,
                    **_pick(row, "kind", "timestamp", "filename", "source_id", "subject", "predicate",
                            "value", "concept_ids", "provenance"),
                    "excerpt": str(row.get("text") or row.get("summary") or "")[:700]})
                break
        else:
            memories.append({"id": key, "state": "参照先が見つかりません"})
    attention = []
    for key in keys:
        row = store.get("concepts", key)
        if row:
            attention.append({"id": key, **_pick(row, "name", "description", "confidence", "activation",
                                "familiarity", "last_accessed", "aliases", "semantic_model", "provenance")})
    concepts = {row["id"] for row in attention}
    thoughts = [{"id":key, **_pick(row,*thought_keys)} for key,row in projection.visible("thoughts",36)]
    candidates = [row for row in thoughts if row.get("status") in {"candidate", "running", "waiting"}][:16]
    reviews = []
    for key, record in projection.visible("observation_reviews",10):
        row = {"id": key, **_pick(record, "document_id", "state", "reason", "at", "model", "request_id",
                                 "sources", "analysis", "knowledge_status", "previous_questions_rechecked",
                                 "attempts", "check", "scope", "repair")}
        if artifacts := _dict(record.get("artifacts")):
            row["decision_ledger"] = {name: {**_pick(artifact, "status", "support", "semantic_status", "reason", "text", "scope"),
                         "refs": [_pick(ref,"document_id","chunk_id","file","label","line","end_line","quote","text")
                                  for ref in _list(artifact.get("refs"))[:4] if isinstance(ref, dict)]}
                         for name,artifact in artifacts.items() if isinstance(artifact,dict)}
        reviews.append(row)
    thread_keys = ("at", "state", "request_id", "review_id", "question", "next_question", "hypothesis", "refs",
                   "selected_method", "reason", "criterion", "result", "history", "skill_application",
                   "analysis_feedback", "resolution_id", "resolution_state", "resolution_reason", "public_resolution")
    threads = [{"id":key, **_pick(row,*thread_keys)} for key,row in projection.visible("inquiry_threads",12)]
    experience = []
    experience_keys = ("at","state","request_id","origin_id","origin_table","question","gap","proposed_task",
                       "model","reason","example_counts","skill_id","evaluation","holdout_score","result")
    for key,record in store.rows("experience_learning",10):
        if not isinstance(record,dict):
            continue
        if "sources" in record:
            # Dataset-bearing records get only structured status. Raw source
            # and replay data remain unavailable even to the GUI sampler.
            if (view:=projection.partitioned_learning_status(key,record)) is not None:
                experience.append(view)
        elif lineage.allows(record):
            experience.append({"id":key,**_pick(record,*experience_keys)})
    for row in reviews:
        try:
            doc = projection.require_document(row.get("document_id"))
        except ReadDenied:
            continue
        if doc:
            row["filename"] = str(doc.get("filename", ""))[:250]
    runtime = runtime_state(app)
    dispatch=_dict(store.get("operational","activity_dispatch",{}))
    sid=dispatch.get("turn_id")
    session=_dict(store.get("operational",sid,{})) if isinstance(sid,str) and dispatch.get("decision") in {
        "cognition_session","waiting_for_internal_recovery","internal_exception_recovery_limit"} else {}
    if not session and dispatch.get("decision")=="waiting_for_human":
        pending=_list(dispatch.get("pending_human"))
        if len(pending)==1 and isinstance(pending[0], dict) \
                and isinstance(pending[0].get("session_id"), str):
            sid=pending[0]["session_id"]
            session=_dict(store.get("operational",sid,{}))
    if session and not lineage.allows(session):
        dispatch={"decision":"waiting_for_source_authority"}
        session={}
    questions=[_bounded(row) for row in _list(state.get("unresolved_questions"))
               if isinstance(row, dict) and not row.get("resolved_at") and lineage.allows(row) and
               (row.get("event_id") == event_key or concepts.intersection(x for x in _list(row.get("concept_ids")) if isinstance(x, str)))][-12:]
    current=None
    if session:
        reason=_dict(session.get("reasoning"))
        ledger=_dict(store.get("operational","session_input:"+sid,{}))
        current={"id":sid,"focus":_dict(session.get("seed")).get("label") or "記録","state":session.get("state"),"stage":session.get("stage"),
                 "inflight_stage":session.get("inference_inflight"),"reason":session.get("reason"),
                 "latest_input":ledger,"pending_human":_dict(session.get("human_exchange")).get("state")}
        # Replace legacy workspace context rather than showing unrelated attention
        # or treating all saved evidence as supplied to the running request.
        event={}; frames=[]; memories=_list(ledger.get("memories")); attention=[]; links=[]; concept_history=[]
        active={"id":sid,"status":session.get("state"),"hypothesis":reason.get("hypothesis")}
        ctx=_dict(session.get("specialist_context"))
        node_ids=[x for x in _list(ctx.get("attention")) if isinstance(x, str)]
        attention=[c for k in node_ids if (c:=store.get("concepts",k,{})) and isinstance(c, dict)]
        links,concept_history=_graph_context(store,node_ids)
        current["topology"]=(session.get("dispatch_selection") or {}).get("topology")
        current["canonical_goal_id"]=session.get("goal_id")
        current["specialist_deltas"]=(session.get("dispatch_selection") or {}).get("specialist_deltas",{})
        questions=([{"question":reason["question"],"state":session.get("state")}] if reason.get("question") else [])
        if "cognition_session" in workers and settings.get("background_enabled") is not False:
            autonomy_state="running"
        elif session.get("state")=="waiting_for_human" and settings.get("background_enabled") is not False:
            autonomy_state="waiting_for_human"
    elif getattr(app,"_legacy_regression",None) is False and dispatch.get("decision") in {
        "waiting_for_session_evidence","waiting_for_human","resource_wait","waiting_for_model","waiting_for_internal_recovery",
        "waiting_for_source_authority"}:
        event={}; frames=[]; memories=[]; attention=[]; links=[]; concept_history=[]; active={}; questions=[]
        state={**state,"attention":[]}
        if dispatch.get("decision")=="waiting_for_source_authority" and not workers and settings.get("background_enabled"):
            autonomy_state="waiting_for_source_authority"
    return {
        "captured_at": now(), "inference": runtime, "observation_pipeline": {"reviews": reviews, "threads": threads, "experience": experience},
        "concepts": attention, "relations": links[:80], "concept_history": concept_history,
        "context": {"autonomy_state": autonomy_state, "session":current, "attention": (session.get("specialist_context") or {}).get("attention",[]) if current else state.get("attention", []), "event": _pick(event, "id", "timestamp", "source", "event_type", "status"),
                    "active": _pick(active, "id", *thought_keys), "memories": memories,
                    "questions": questions,
                    "contributions": [_bounded(row) for row in frames if row.get("event_id") == event_key][-12:]},
        "experience_access": _experience_rows(store,lineage=lineage),
        "activities": {"dispatch":dispatch,
                       "cognition_sessions":[{"id":key,"state":row.get("state"),"stage":row.get("stage"),
                          "reason":row.get("reason"),"understanding":row.get("reasoning"),
                          "journal":[{**_pick(e,"kind","status","action","reason","at","phase","model","skill_ids","effect_status",
                                               "source","attachment","attachment_document_ids","conditions","attempt",
                                               "remaining_gap","retrieved","memory_ids","semantics_independently_verified",
                                               "task","missing","datasets","evaluation","application","provenance","interpretation","plan_error",
                                               "comparison_sources","search_match_detail"),
                                      "wire_attachment_attempts":[{"request_started":_dict(d).get("http_request_started",False),
                                         "response_received":_dict(d).get("http_response_received",False),
                                         "sources":[x for x in _list(_dict(d).get("wire_sources")) if isinstance(x,dict) and str(x.get("id","")).startswith("A")]}
                                         for d in _list(_dict(e).get("diagnostics")) if _dict(d).get("wire_sources")]}
                                     for e in _list(row.get("journal"))[-8:] if isinstance(e, dict)]}
                          for key,row in store.rows("operational",6,kind="cognition_session") if isinstance(row,dict) and lineage.allows(row)],
                       "calculation_forecasts": [
                           {"id":key,**_pick(row,"session_id","model","value","phase","scope","at")}
                           for key,row in store.rows("operational",8,kind="calculation_forecast") if isinstance(row,dict) and lineage.allows(row)],
                       "calculation_forecast_comparisons": [
                           {"id":key,**_pick(row,"session_id","forecast_id","status","scope","reason","measured_receipt",
                                           "comparison","absolute_difference","output_type","at")}
                           for key,row in store.rows("operational",8,kind="calculation_forecast_comparison") if isinstance(row,dict) and lineage.allows(row)],
                       "typed_recovery_receipts":[
                           {"id":key,**_pick(row,"at","session_id","category","status","from_state","to_state","scope",
                                          "phase","method","basis","matching_rejections","failure_kind","consecutive",
                                          "from_session","source","parked_receipt","adopted_source_receipt",
                                          "output_hash","execution_hash","evidence_locations")}
                           for key,row in store.rows("operational",12,kind="cognition_stall_receipt") if isinstance(row,dict) and lineage.allows(row)],
                       "cognitive_center":[_pick(r,"id","state","at","reason","focus","provisional_interest","provisional_goal","public_task_id","findings","receipts","inquiry_id","search")
                                           for _,r in store.rows("operational",4,kind="cognitive_center") if lineage.allows(r)],
                       "candidates": candidates, "recent": thoughts[:12],
                       "waiting_or_deferred": [r for r in thoughts if r.get("status") in {"waiting","deferred"}][:8],
                       "inquiry_resolution": [_resolution_view(key,row)
                                                for key,row in store.rows("operational",8,kind="inquiry_resolution") if isinstance(row,dict) and lineage.allows(row)],
                       "grounded_outcomes": [{"id":key, **_pick(row,"at","route","state","decision","thought_id",
                                              "source_record","result","result_evidence_ids")}
                                             for key,row in store.rows("operational",8,kind="grounded_activity_result") if isinstance(row,dict) and lineage.allows(row)],
                       "outcomes": _records(store, "history", 12, ("kind", "gain", "quality", "timestamp",
                            "concept_ids", "result_evidence_ids", "error", "thought_id", "selection_evidence"))},
        "growth": {"running_workers": workers, "research": _records(store, "research_sources", 8, ("title", "status", "timestamp", "confidence", "claim_ids", "query")),
                   "experiments": _records(store, "experiments", 8, ("passed", "repeatable", "score", "baseline_score", "runtime", "timestamp")),
                   "learning": _records(store, "learning_results", 8, ("status", "task", "holdout_score", "used_skills", "recorded_at", "generation")),
                   "evolution": _records(store, "evolution_candidates", 8, ("status", "target_capability", "identified_problem", "experiment_ids", "expected_improvement")),
                   "generation": _records(store, "generation_history", 5, ("generation", "status", "created_at", "candidate", "skills")),
                   "skills": _records(store, "skills", 8, ("task", "generation_acquired", "evaluation_results")),
                   "observation": [{"id":key, **_pick(row,"state","verdict","at","source","module")}
                                   for key,row in projection.visible("source_inquiries",12)]},
        "emotion": store.get("emotion_states", "current", {}),
    }


def _experience_rows(store,*,lineage=None):
    out = []
    try:
        rows = store.rows("experience_access", 12)
    except Exception:
        return out
    for _, row in rows:
        if not isinstance(row, dict):
            continue
        references = []
        for item in _list(row.get("references"))[:3]:
            if not isinstance(item, dict):
                continue
            try:
                if lineage is not None and not lineage.allows(item):
                    continue
            except Exception:
                continue
            references.append({**_pick(item, "kind","status","headline","supplied","cited"),
                "sources": [_pick(source,"table","id","entry","file","line","end_line",
                                  "sha256","chunk","resolution")
                            for source in _list(item.get("sources"))[:6]]})
        out.append({"at": row.get("at"), "consumer": row.get("consumer"),
                    "mode": row.get("mode"), "references": references})
    return out


def _experience_report(rows):
    lines=[]
    for row in rows:
        consumer={"activity":"自律活動","dialogue":"対話"}.get(row.get("consumer"), "不明")
        lines.append(f"{row.get('at','')} ｜ {consumer} ｜ {row.get('mode','')}")
        for item in _list(_dict(row).get("references")):
            item = _dict(item)
            flags=("入力あり" if item.get("supplied") else "入力確認なし")+"／"+("参照あり" if item.get("cited") else "参照なし")
            lines.append(f"  {item.get('kind')} / {item.get('status')} ｜ {flags} ｜ {item.get('headline')}")
            for src in _list(item.get("sources")):
                src = _dict(src)
                loc=f" {src['file']}:{src.get('line') or '?'}–{src.get('end_line') or '?'}" if src.get("file") else ""
                label=f" [{src['resolution']}]" if src.get("resolution") else ""
                check=f" SHA-256={src['sha256']}" if src.get("sha256") else ""
                entry=f" entry={src['entry']}" if src.get("entry") else ""
                lines.append(f"    {src.get('table')}:{src.get('id')}{entry}{loc}{label}{check}")
    return "\n".join(lines) if lines else "経験の参照記録はまだありません。"


def _format(record, limit=28000):
    return json.dumps(record, ensure_ascii=False, indent=2, default=str)[:limit]


def _time(stamp):
    try:
        return datetime.fromisoformat(str(stamp)).astimezone().strftime("%H:%M:%S")
    except (TypeError, ValueError):
        return "--:--:--"


def _point(index, total):
    # Stable layout; no fictitious activity or animation.
    angle = (2 * math.pi * index / max(1, total)) - math.pi / 2
    return 140 * math.cos(angle), 125 * math.sin(angle)


def color(name):
    return QColor(name)


class Network(QGraphicsView):
    def __init__(self, selected):
        super().__init__()
        self.scene_data = QGraphicsScene(self)
        self.setScene(self.scene_data)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setMinimumHeight(260)
        self.scene_data.selectionChanged.connect(self._selection)
        self.lookup = {}
        self.selected = selected

    def _selection(self):
        selection = self.scene_data.selectedItems()
        if selection and (key := selection[0].data(0)):
            self.selected(key)

    def render_frame(self, frame):
        concepts = frame.get("concepts", [])
        locations = {row["id"]: _point(i, len(concepts)) for i, row in enumerate(concepts)}
        selected = self.scene_data.selectedItems()
        keep = selected[0].data(0) if selected else None
        self.scene_data.clear()
        self.lookup = {row["id"]: row for row in concepts}
        if not concepts:
            self.scene_data.addSimpleText("活性化した概念の記録なし")
        for row in frame.get("relations", []):
            source, target = row.get("source_id"), row.get("target_id")
            if source not in locations or target not in locations:
                continue
            item = self.scene_data.addLine(*locations[source], *locations[target], QPen(color("#728ca4"), 1.6))
            item.setToolTip(str(row.get("relation_type", "")))
        for row in concepts:
            key = row["id"]
            x, y = locations[key]
            activation = row.get("activation")
            size = 8 + 10 * min(1, max(0, activation)) if isinstance(activation, (int, float)) else 8
            brush = "#42bd9f" if key in frame.get("context", {}).get("attention", []) else "#7185bb"
            item = self.scene_data.addEllipse(x-size, y-size, size*2, size*2, QPen(color("#142433"), 2), QBrush(color(brush)))
            item.setFlag(item.GraphicsItemFlag.ItemIsSelectable, True)
            item.setData(0, key)
            item.setZValue(1)
            label = self.scene_data.addSimpleText(str(row.get("name") or key)[:21])
            label.setPos(x-size, y+size)
            label.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
            if key == keep:
                item.setSelected(True)
        self.scene_data.setSceneRect(self.scene_data.itemsBoundingRect().adjusted(-25, -25, 25, 25))
        self.fitInView(self.scene_data.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fitInView(self.scene_data.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)


class EmotionPlot(QGraphicsView):
    axes = (("valence", "快・不快", "#087e74"), ("arousal", "覚醒", "#ac3c57"),
            ("curiosity", "好奇心", "#385ace"), ("frustration", "苛立ち", "#91411d"),
            ("satisfaction", "満足", "#6e3dad"), ("perceived_control", "制御感", "#347023"),
            ("social_interest", "社会的関心", "#0774a3"))

    def __init__(self):
        super().__init__()
        self.chart = QGraphicsScene(self)
        self.setScene(self.chart)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setMinimumHeight(200)

    def render_series(self, frames):
        self.chart.clear()
        points = {}
        for _, row in frames:
            record = row.get("emotion", {})
            if stamp := record.get("timestamp"):
                points[stamp] = record
        minimum, maximum = 34, 535
        def plot_y(value):
            return 132 - 105 * value
        for value in (0., .5, 1.):
            y = plot_y(value)
            self.chart.addLine(minimum, y, maximum, y, QPen(color("#bbc8d7"), .6))
            self.chart.addSimpleText(str(value)).setPos(0, y-7)
        if not points:
            self.chart.addSimpleText("疑似感情の記録なし").setPos(minimum, 6)
        for index, (key, label, shade) in enumerate(self.axes):
            pen = QPen(color(shade), 1.4)
            legend = self.chart.addSimpleText(label)
            legend.setBrush(QBrush(color(shade)))
            legend.setPos(minimum + 70 * index, 144)
            previous = None
            for i, record in enumerate(points.values()):
                value = record.get(key)
                if not isinstance(value, (int, float)) or not 0 <= value <= 1:
                    previous = None
                    continue
                x, y = minimum + (maximum-minimum)*i/max(1, len(points)-1), plot_y(value)
                if previous:
                    self.chart.addLine(*previous, x, y, pen)
                self.chart.addEllipse(x-1.5,y-1.5,3,3,pen,QBrush(color(shade)))
                previous = x,y
        self.chart.setSceneRect(self.chart.itemsBoundingRect().adjusted(-4,-5,7,5))
        self.fitInView(self.chart.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)


def _text_area():
    area = QPlainTextEdit()
    area.setReadOnly(True)
    return area


class ObservationWindow(QMainWindow):
    def __init__(self, bridge, path, parent=None):
        super().__init__(parent, Qt.WindowType.Window)
        self.setWindowTitle("EVA | 認知観測")
        self.resize(1110, 735)
        self.bridge = bridge
        self.path = Path(path).resolve()
        self.feed = None
        self.pending = False
        self.pending_since = None
        self.cursor = 0
        self.missed = 0
        self.records = deque(maxlen=512)
        self.frames = deque(maxlen=240)
        self._memory_revision = None
        self._memory_floor = None
        self._history_references = None
        self.current_frame = {}
        self.previous_network = None
        self.watching_live = True
        self.reasoning_text = {}
        self.sampled_at = None
        self.live_inference = {}
        self.frame_index = 0
        self.playing = False
        self.dropped_frames = 0
        self._setup()
        self.timer = QTimer(self)
        self.timer.timeout.connect(self._pump)
        self.timer.setInterval(300)
        self.sample_timer = QTimer(self)
        self.sample_timer.timeout.connect(self._request)
        self.sample_timer.setInterval(1500)

    def _setup(self):
        root = QWidget()
        box = QVBoxLayout(root)
        self.setCentralWidget(root)
        controls = QHBoxLayout()
        self.live = QCheckBox("ライブ")
        self.live.setChecked(True)
        self.live.toggled.connect(self._set_live)
        controls.addWidget(self.live)
        self.play = QPushButton("再生")
        self.play.clicked.connect(self._play)
        controls.addWidget(self.play)
        self.slider = QSlider(Qt.Orientation.Horizontal)
        self.slider.setEnabled(False)
        self.slider.setRange(0, 0)
        self.slider.valueChanged.connect(self._seek)
        controls.addWidget(self.slider, 1)
        self.status = QLabel("観測待ち")
        self.status.setTextFormat(Qt.TextFormat.PlainText)
        controls.addWidget(self.status)
        box.addLayout(controls)
        self.run_status = QLabel("推論状態を取得中")
        self.run_status.setTextFormat(Qt.TextFormat.PlainText)
        box.addWidget(self.run_status)
        scope = QLabel("閲覧中のみ採取。再生はこのセッションの保持範囲内です。推論表示はモデルが公開した内容に限ります。")
        scope.setWordWrap(True)
        box.addWidget(scope)
        self.tabs = QTabWidget()
        box.addWidget(self.tabs)
        network_box = QSplitter(Qt.Orientation.Horizontal)
        self.network = Network(self._node_details)
        self.node_info = _text_area()
        self.node_info.setPlainText("概念をクリックすると、実際に保存された記録を表示します。")
        network_box.addWidget(self.network)
        network_box.addWidget(self.node_info)
        self.tabs.addTab(network_box, "認知ネットワーク")
        self.context = _text_area()
        self.activities = _text_area()
        self.growth = _text_area()
        self.timeline = _text_area()
        self.pipeline = _text_area()
        self.experience_access = _text_area()
        self.tabs.addTab(self.context, "注意・記憶・疑問")
        self.tabs.addTab(self.experience_access, "経験の参照元")
        self.tabs.addTab(self.pipeline, "資料の検討と次の活動")
        self.tabs.addTab(self.activities, "候補・選択")
        self.tabs.addTab(self.growth, "研究・学習・進化")
        em = QWidget()
        el = QVBoxLayout(em)
        el.addWidget(QLabel("EVAの実測内部変数。横軸は観測順（等時間間隔ではありません）。"))
        self.emotions = EmotionPlot()
        el.addWidget(self.emotions, 1)
        self.emotion_details = _text_area()
        self.emotion_details.setMaximumHeight(125)
        el.addWidget(self.emotion_details)
        self.tabs.addTab(em, "疑似感情")
        inference = QSplitter(Qt.Orientation.Vertical)
        self.runtime = _text_area()
        self.reasoning = _text_area()
        self.reasoning.setPlaceholderText("モデルが公開した推論テキストのみ表示。非公開・未提供なら表示されません。")
        self.reasoning.document().setMaximumBlockCount(400)
        inference.addWidget(self.runtime)
        inference.addWidget(self.reasoning)
        self.tabs.addTab(inference, "推論・待機・失敗")
        self.tabs.addTab(self.timeline, "時系列")

    def showEvent(self, event):
        super().showEvent(event)
        if self.feed is None:
            self.feed = feed.attach(self.path)
            self.cursor = 0
        self.timer.start()
        self.sample_timer.start()
        self._request()

    def hideEvent(self, event):
        self.timer.stop()
        self.sample_timer.stop()
        if self.feed is not None:
            feed.detach(self.path, self.feed)
            self.feed = None
        # A hidden observation window cannot retain a previously allowed
        # source body for replay before the next authenticated sample.
        self._redact_playback(recover=True)
        super().hideEvent(event)

    def _request(self):
        if self.isMinimized():
            return
        if self.pending and self.pending_since is not None:
            waited = int(time.monotonic() - self.pending_since)
            if waited >= 10:
                # A wedged sample used to leave the last frame
                # labelled ライブ indefinitely.
                self.status.setText(
                    f"観測取得を{waited}秒待っています（表示は前回の状態）")
            return
        if self.feed is not None and not self.pending:
            self.pending = self.bridge.call("observation_frame", sample)
            self.pending_since = time.monotonic() if self.pending else None

    def failed(self, error):
        self.pending = False
        self.pending_since = None
        if self.feed:
            self.status.setText(f"観測取得エラー: {error}")

    def _redact_playback(self, *, recover):
        self.playing = False
        self.play.setText("再生")
        if recover and self._history_references is None:
            self._history_references = [references(frame) for _, frame in self.frames]
        elif not recover:
            self._history_references = None
        self.frames = deque(((stamp,telemetry(frame)) for stamp,frame in self.frames),maxlen=240)
        self.records = deque(((stamp, kind, data) for stamp, kind, data in self.records
                              if kind != "reasoning_delta"), maxlen=512)
        self.reasoning_text.clear()
        self._set_text(self.reasoning, "")
        self._set_text(self.node_info, "")
        current = (self.frames[-1 if self.watching_live else self.frame_index][1] if self.frames else {})
        self._show_frame(current)

    def update_memory_scope(self, value):
        revision = revision_token(value)
        floor = self._memory_floor
        if revision is not None and floor is not None:
            if any(a < b for a,b in zip(revision[:2],floor[:2])):
                return False
            if revision[:2] == floor[:2] and (revision != floor or self._memory_revision is None):
                revision = None  # A queued same-epoch frame cannot restore uncertain authority.
        if revision is not None:
            self._memory_floor = revision
        if revision != self._memory_revision or revision is None:
            self._memory_revision = revision
            self._redact_playback(recover=revision is not None)
        return revision is not None

    def accept(self, frame):
        self.pending = False
        self.pending_since = None
        if self.feed is None or not isinstance(frame, dict):
            return
        if not self.update_memory_scope(frame.get("gui_memory_revision")):
            return
        self.sampled_at = frame.get("captured_at") or now()
        frame = {key:value for key,value in frame.items() if key not in ("captured_at","gui_memory_revision")}
        if self._history_references is not None:
            self.frames = deque(((stamp,reproject(old,proof,frame))
                                 for (stamp,old),proof in zip(self.frames,self._history_references,strict=True)),maxlen=240)
            self._history_references = None
        self.live_inference = frame.get("inference", {})
        if not self.frames or frame != self.frames[-1][1]:
            self._record_frame(self.sampled_at, frame)
        if self.watching_live:
            self._show_frame(self.frames[-1][1])
            self._show_runtime()
        elif self.frames:
            self._seek(self.frame_index)

    def _record_frame(self, stamp, frame):
        if len(self.frames) == self.frames.maxlen:
            self.dropped_frames += 1
            if not self.watching_live and self.frame_index > 0:
                self.frame_index -= 1
        self.frames.append((stamp, frame))
        self.slider.blockSignals(True)
        try:
            self.slider.setMaximum(len(self.frames)-1)
            self.slider.setValue(len(self.frames)-1 if self.watching_live else self.frame_index)
        finally:
            self.slider.blockSignals(False)

    def _pump(self):
        if self.feed is None:
            return
        records, self.cursor, dropped = self.feed.read(self.cursor)
        self.missed += dropped
        for _, stamp, kind, data in records:
            if kind == "reasoning_delta":
                if (self._memory_revision is None or self._history_references is not None
                        or revision_token(data.get("memory_revision")) != self._memory_revision):
                    continue
                data = {key:value for key,value in data.items() if key != "memory_revision"}
            self.records.append((stamp, kind, data))
            if kind == "reasoning_delta":
                key = data["request_id"]
                before = self.reasoning_text.pop(key, "")
                combined = before + data["text"] + (" [一部省略]" if data.get("omitted_chars") else "")
                self.reasoning_text[key] = ("[前半は観測保持範囲外] " + combined[-12000:]
                                            if len(combined) > 12000 else combined)
                while len(self.reasoning_text) > 6:
                    self.reasoning_text.pop(next(iter(self.reasoning_text)))
        if (self._history_references is None and self._memory_revision is not None and records
                and self.frames and any(kind != "reasoning_delta" for _, _, kind, _ in records)):
            projected = _overlay_inference(self.live_inference, self.records, self.sampled_at)
            self._record_frame(now(), {**self.frames[-1][1], "inference": projected})
        if self.watching_live:
            if records:
                # Reasoning deltas alone do not need a full frame render.
                if any(kind != "reasoning_delta" for _, _, kind, _ in records):
                    self._show_frame(self.frames[-1][1] if self.frames else {})
                self._show_runtime()
            if self.frames:
                self.status.setText(self._label(self.frames[-1][0], "ライブ"))
        elif self.playing and self.frame_index < len(self.frames)-1:
            self.slider.setValue(self.frame_index + 1)
        elif self.playing:
            self.playing = False
            self.play.setText("再生")

    def _label(self, stamp, mode):
        return f"{mode} | {_time(stamp)} | 保持外: 状態 {self.dropped_frames} / ストリーム {self.missed}"

    def _set_live(self, live):
        self.watching_live = live
        self.slider.setEnabled(not live)
        self.playing = False
        self.play.setText("再生")
        if self.frames:
            if live:
                self._show_frame(self.frames[-1][1])
                self._show_runtime()
            else:
                self._seek(self.slider.value())

    def _play(self):
        if self.playing:
            self.playing = False
        else:
            self.live.setChecked(False)
            if self.frames and self.frame_index == len(self.frames)-1:
                self.slider.setValue(0)
            self.playing = bool(self.frames)
        self.play.setText("停止" if self.playing else "再生")

    def _seek(self, index):
        if self.watching_live or not 0 <= index < len(self.frames):
            return
        self.frame_index = index
        stamp, frame = self.frames[index]
        self.status.setText(self._label(stamp, "再生"))
        self._show_frame(frame)
        self._show_runtime(until=stamp)

    def _show_frame(self, frame):
        frame = _dict(frame)
        self.current_frame = frame
        if frame.get("sample_error"):
            self.status.setText(f"観測取得エラー: {frame['sample_error']}")
        network = (frame.get("concepts"), frame.get("relations"), frame.get("context", {}).get("attention"))
        if self.previous_network != network:
            self.network.render_frame(frame)
            self.previous_network = network
        selection = self.network.scene_data.selectedItems()
        if selection:
            self._node_details(selection[0].data(0))
        ctx = _dict(frame.get("context"))
        attention = [row.get("name") or row.get("id") or "概念"
                     for row in _list(frame.get("concepts")) if isinstance(row, dict)]
        autonomy_label = {"waiting_for_human":"返答待ち", "paused": "一時停止", "running": "処理中", "idle": "待機中", "unknown": "未取得"}
        summary = "自律活動： " + autonomy_label.get(ctx.get("autonomy_state"), "未取得") + "\n注意： " + ("、".join(attention) or "記録なし")
        if current := ctx.get("session"):
            summary += "\n対象： " + str(current.get("focus") or "記録") + " ｜ " + str(current.get("inflight_stage") or current.get("stage"))
            deltas = _dict(current.get("specialist_deltas"))
            if deltas:
                summary += "\n専門機構の順位補正： " + " / ".join(
                    f"{name} {delta:+.3f}" for name,delta in deltas.items()
                    if isinstance(delta, (int, float)) and delta)
            latest_input = _dict(current.get("latest_input"))
            if latest_input.get("at"):
                summary += "\n最終送信確認済み： " + str(latest_input["at"])
        if hypothesis := ctx.get("active", {}).get("hypothesis"):
            summary += "\n現在の仮説： " + hypothesis
        if ctx.get("questions"):
            summary += "\n疑問： " + " / ".join(
                str(_dict(row).get("question","")) for row in _list(ctx["questions"]))
        self._set_text(self.context, summary + "\n\n" + _format(ctx))
        self._set_text(self.experience_access,
                       "モデルへの入力と、採用した回答・思考が引用した記録を区別します。\n"
                       "保存記録を直接表示した場合は record_excerpt_fallback です。\n\n"+
                       _experience_report(frame.get("experience_access", [])))
        self._set_text(self.pipeline, _pipeline_report(frame.get("observation_pipeline", {})))
        prior = self.frames[self.frame_index][0] if not self.watching_live and self.frames else None
        ranking = [row for stamp, kind, row in self.records if kind.startswith("activity_")
                   and (prior is None or stamp <= prior)][-16:]
        data=_dict(frame.get("activities"))
        decisions={"waiting_for_runnable_evidence":"実行できる根拠を待っています",
                   "waiting_for_independent_evidence":"照合に使える別資料が見つからず待機",
                   "waiting_after_resolution":"手段を検討済み。進められる方法がないため新しい根拠を待機",
                   "waiting_after_local_analysis":"保存資料上での計算結果を記録済み。未解決点の新しい根拠を待機",
                   "waiting_after_local_check":"照合結果は保存済み。次に検討する新しい根拠を待機",
                   "waiting_for_model":"推論経路の回復または再試行時刻を待機",
                   "background_reasoning_disabled":"自律推論は設定で無効",
                   "no_viable_route":"設定内で利用できる推論経路なし",
                   "needs_independent_source":"独立した関連資料が必要",
                   "needs_related_observation":"追加観測が必要",
                   "linked_local_inquiry":"既存の問いに接続し、新しい根拠を待機",
                   "needs_verified_local_references":"関連する検証済み資料が必要",
                   "uncertain_gap":"不足の種類を判定できず待機",
                   "new_source_available":"新しい資料を根拠に再選択",
                   "selected_activity":"活動を選択",
                   "resource_wait":"資源保護中。活動を保留し、復帰後に再開",
                   "waiting_for_internal_recovery":"内部例外。保存済みの認知状態から再開待ち",
                   "internal_exception_recovery_limit":"内部例外が反復したため活動を保留",
                   "missing_grounding":"候補を支える根拠がない",
                   "unbound_experiment":"検証に使うデータセットが未指定",
                   "dataset_not_eligible":"指定データセットを実行できない",
                   "no_reproducible_archive":"再検討できる評価記録がない",
                   "duplicate_pending":"同じ根拠の候補が待機中",
                   "already_checked_no_new_evidence":"新しい根拠がなく再実行しない",
                   "local_only_evidence":"非公開の根拠は外部検索に送らない",
                   "needs_validated_examples":"分離された訓練・評価・再適用例が必要",
                   "research_waiting_permission_or_budget":"研究の許可・間隔・資源条件を待機",
                   "ranked_not_selected":"採点済み。他候補を優先",
                   "same_input_method_review_pending":"同じ検索語と根拠で再試行する前に、実行可能な見直し候補を優先",
                   "selected_grounded":"根拠に結び付いた活動を選択",
                   "waiting_for_inference_budget":"入力予算で保留。根拠は保存済み",
                   "waiting_for_inference_recovery":"技術的な推論失敗で保留。完了済みの段階と資料は保存済み",
                   "waiting_after_document_interpretation":"資料上の解釈を保存済み。実測ではない",
                   "evaluating_inquiry_resolution":"疑問を解くための手段・費用・権限を検討中"}
        reasons=[]
        for row in [r for r in [*_list(data.get("candidates"))[:8],*_list(data.get("waiting_or_deferred"))[:8]] if isinstance(r,dict)]:
            reason=row.get("decision")
            if reason and (line:=f"{decisions.get(reason,reason)} ｜ {row.get('hypothesis','')}") not in reasons:
                reasons.append(line)
        status=data.get("dispatch",{}).get("decision","")
        readable=([decisions.get(status,status)] if status else [])+reasons
        states={"prior_method_blocked":"既に試した手段なので再実行しなかった",
                "passive_wait":"新しい根拠を待機",
                "technical_retry":"技術的な失敗・再試行",
                "source_bound_resume":"出典が確認できる別資料で再開",
                "isolated_outcome":"隔離計算の再現。現場成果は未判定"}
        recovery=[r for r in _list(data.get("typed_recovery_receipts")) if isinstance(r,dict)]
        readable += [f"{states.get(r.get('category'),r.get('category'))} ｜ {r.get('status')}"
                     for r in recovery[:5]]
        analysis_log=_list(data.get("inquiry_resolution"))
        details={k:v for k,v in data.items() if k!="inquiry_resolution"}
        self._set_text(self.activities, "\n".join(readable)+"\n\n"+
                       _format({"inquiry_resolution":analysis_log},limit=24000)+"\n\n"+
                       _format({"実測した活動選択": ranking, **details}))
        self._set_text(self.growth, _format(frame.get("growth", {})))
        series = list(self.frames) if self.watching_live else list(self.frames)[:self.frame_index+1]
        signature = [_dict(row.get("emotion")).get("timestamp") for _, row in series]
        if getattr(self, "_last_emotions", None) != signature:
            self._last_emotions = signature
            self.emotions.render_series(series)
        self._set_text(self.emotion_details, _format(frame.get("emotion", {})))

    def _node_details(self, key):
        frame = self.current_frame
        row = self.network.lookup.get(key, {})
        ctx = _dict(frame.get("context"))
        related = [link for link in _list(frame.get("relations")) if isinstance(link, dict)
                   if key in {link.get("source_id"), link.get("target_id")}]
        # Recall is event-level unless the memory itself explicitly records a concept link.
        self._set_text(self.node_info, _format({
            "概念記録": row, "関係・出典": related,
            "概念の登場履歴（保存済み直近分。獲得時点の推定なし）": [
                record for record in frame.get("concept_history", []) if key in record["concept_ids"]],
            "概念との紐付けが記録された記憶": [mem for mem in ctx.get("memories", []) if key in (mem.get("concept_ids") or [])],
            "同じ認知イベントで参照された記憶（直接関連は未確認）": _list(ctx.get("memories")),
            "概念を用いた機構の成果": [item for item in frame.get("activities", {}).get("outcomes", [])
                                     if key in _list(item.get("concept_ids"))]}))

    @staticmethod
    def _set_text(widget, value):
        # Avoid resetting reading/scrolling on unchanged state.
        if getattr(widget, "_eva_last", None) != value:
            widget._eva_last = value
            scrollbar = widget.verticalScrollBar()
            position = scrollbar.value()
            at_end = position >= scrollbar.maximum()
            widget.setPlainText(value)
            scrollbar.setValue(scrollbar.maximum() if at_end else position)

    def _show_runtime(self, until=None):
        rows = [(stamp, kind, row) for stamp, kind, row in self.records if until is None or stamp <= until]
        runtime = [(stamp, kind, row) for stamp, kind, row in rows if kind != "reasoning_delta"]
        inflight = (_overlay_inference(self.live_inference, runtime, self.sampled_at)
                    if until is None else self.current_frame.get("inference", {}))
        running = inflight.get("running", [])
        self.run_status.setText(_runtime_label(inflight))
        phases = {"provider":"モデル推論中", "processing":"準備・処理中",
                  "planning":"準備中", "endpoint_wait":"推論先の空き待ち",
                  "backend_wait":"推論先の空き待ち", "queued":"要求待機中"}
        state_report = ("\n".join(f"{phases.get(r.get('stage'), r.get('stage','不明'))}"
                                  f" · {r.get('task','不明')} · {r.get('model') or 'モデル情報未取得'}"
                                  f" ({r['request_id']})" for r in running + inflight.get("waiting", []))
                        or _runtime_label(inflight)) + "\n\n"
        self._set_text(self.runtime, state_report + ("\n".join(f"{_time(stamp)}  {kind}  {json.dumps(row, ensure_ascii=False, default=str)}"
                                               for stamp, kind, row in runtime[-30:]) or "この観測区間の推論記録なし"))
        pieces = self.reasoning_text
        if until is not None:
            pieces = {}
            for _, kind, row in rows:
                if kind == "reasoning_delta":
                    key = row["request_id"]
                    before = pieces.pop(key, "")
                    pieces[key] = (before + row["text"])[-12000:]
        # Do not label the previous request's stream as the running request's.
        current_request = next((row.get("request_id") for _, kind, row in reversed(runtime)
                                if kind in {"inference_queued", "inference_started", "inference_finished",
                                            "inference_endpoint_wait", "inference_cancelled"}
                                and row.get("request_id")), None)
        if until is None and running and current_request not in {r["request_id"] for r in running}:
            current_request = running[-1]["request_id"]
        unobserved = [row.get("request_id") for _, kind, row in rows
                      if kind == "reasoning_unobserved"]
        escaped = (f"要求 {current_request}\n{pieces[current_request]}"
                   if current_request in pieces else "")
        if unobserved and not escaped:
            escaped = ("（観測開始前に始まった推論のため、推論テキストは"
                       "保持されていません）")
        self._set_text(self.reasoning, escaped)
        timeline = [(stamp, f"{kind}  {row.get('task', '')}  {row.get('reason', '')}") for stamp, kind, row in runtime]
        timeline.extend((stamp, f"状態更新: {_runtime_label(frame.get('inference', {}))} / "
                               f"{frame.get('context', {}).get('event', {}).get('event_type', '未記録')}")
                        for stamp, frame in self.frames if until is None or stamp <= until)
        self._set_text(self.timeline, "\n".join(f"{_time(stamp)}  {text}" for stamp, text in sorted(timeline)[-130:]))
