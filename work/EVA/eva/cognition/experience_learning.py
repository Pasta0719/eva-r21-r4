"""Turn grounded unsuccessful activity into small supervised DSL experiments.

Observed text is never executable. The model can select a dataset, not supply a
label, change a split, select permissions, run code, or accept a candidate.
"""
from __future__ import annotations

import asyncio
import json
from time import monotonic

from ..intelligence.backends import InferenceUnavailable
from ..intelligence.prompt_budget import Packet
from ..kernel import canonical, digest, elapsed, now, uid
from ..learning import Task, input_signature as input_key, task_description
from ..observation_feed import publish
from ..perception.documents import chunks, indexed_stamp
from ..perception.file_access import ReadDenied
from ..perception.example_manifest import parse_selected_table, parse_table, unique
from .inquiry_threads import related
from .semantic import object_schema


def task_key(group, entries):
    spec = group["spec"]
    return "experience:" + digest([spec["input_type"], spec["output_type"],
        [sorted(canonical([input_key(x), input_key(y)]) for x, y in entries[split])
         for split in ("training", "holdout")]])


# Protected capture may abstain before spending a trial. A real denial or
# an incomplete comparison must never masquerade as this ordinary miss.
PAIRED_OUTSIDE_SCOPE = object()
PAIRED_CAPTURE_SPENT = object()

DECISION = object_schema(
    gap={"type": "string", "enum": ["information", "knowledge", "capability", "unclear"]},
    dataset={"type": "string", "maxLength": 4},
    reason={"type": "string", "maxLength": 180},
    task={"type": "string", "maxLength": 120},
)

MAX_REOPENINGS = 3


def capability_fingerprint(store):
    from ..learning.method_evidence import capability_fingerprint as _fp
    return _fp(store)


def _reopen_after_change(store, existing):
    if existing.get("reopen_count", 0) >= MAX_REOPENINGS:
        return False
    recorded = existing.get("capability_fingerprint")
    # A record from before fingerprints existed reopens once on the
    # strength of whatever has changed since; the reopening itself is
    # counted, so this cannot repeat unboundedly.
    return recorded is None or recorded != capability_fingerprint(store)


class ExperienceLearning:
    def __init__(self, store, deliberation, evolution, lock):
        self.store, self.deliberation, self.evolution, self.lock = store, deliberation, evolution, lock
        self.cached = None
        self.retry_at = 0.
        # In-process supervisor hook, never supplied by model, user text or
        # the DB. Absent outside explicitly protected disposable trials.
        self._protected_paired_acquisition = None

    def _save(self, row, state, **extras):
        value = {**row, **extras, "state": state, "at": now()}
        self.store.put("experience_learning", row["id"], value)
        publish(self.store, "experience_" + state, request_id=value.get("request_id"), task="think",
                reason=value.get("reason"))
        return value

    def tables(self):
        # Authorization, cache selection and actual raw reads share one local
        # snapshot. Put current authority in the cache key, including ABA.
        with self.store.transaction():
            docs=[]
            exclusions={}
            def excluded(reason):
                exclusions[reason]=exclusions.get(reason,0)+1
            from .independent_material import usable
            for ext in (".json",".csv"):
                # Paginate by id: a document library past one page must
                # not silently drop later material from consideration.
                cursor=""
                documents=[]
                while True:
                    page=self.store.db.execute(
                        "SELECT id,body FROM observed_documents WHERE id>? "
                        "AND json_extract(body,'$.status')='complete' "
                        "AND json_extract(body,'$.ext')=? "
                        "ORDER BY id LIMIT 512",(cursor,ext)).fetchall()
                    if not page:
                        break
                    cursor=page[-1][0]
                    documents.extend((key,json.loads(body)) for key,body in page)
                for key,doc in documents:
                    chars=doc.get("characters")
                    # No watch directory or reply attachment in this independent
                    # selection. A separately bound reply may train its own session.
                    if (doc.get("id")!=key or doc.get("manual_selection") is not True
                            or doc.get("cognition_reply_request") or type(chars) is not int
                            or not 0<chars<=262144 or not isinstance(doc.get("sha256"),str)):
                        excluded("document_shape_or_selection")
                        continue
                    if doc.get("independent_ticket") and not usable(self.store, doc["independent_ticket"]):
                        excluded("independent_ticket_unusable")
                        continue
                    try:
                        docs.append((key,doc,indexed_stamp(self.store,doc)))
                    except ReadDenied:
                        excluded("source_authority")
                        continue
            stamp=tuple((key,binding) for key,_,binding in docs)
            if self.cached and stamp==self.cached[0]:
                return self.cached[1]
            groups,seen={},set()
            for key,doc,binding in docs:
                ticket = doc.get("independent_ticket")
                material = (doc["sha256"], ticket)
                if material in seen:
                    continue
                parts=list(chunks(self.store,doc))
                if not parts or any(not p for p in parts):
                    excluded("chunk_missing")
                    continue
                body="".join(p["text"] for p in parts)
                if len(body)!=doc["characters"]:
                    excluded("character_count_mismatch")
                    continue
                try:
                    parsed=parse_selected_table(body,doc["ext"])
                except (ValueError,TypeError,UnicodeError,OverflowError):
                    parsed=None
                if not parsed:
                    excluded("table_parse_failed")
                    continue
                spec,split,records=parsed
                seen.add(material)
                identity = digest([spec, ticket]) if ticket else digest(spec)
                group=groups.setdefault(identity,{"spec":spec,"training":[],"holdout":[],"replay":[],
                    "_source_bindings":{}, **({"_independent_ticket": ticket} if ticket else {})})
                group[split].append((key,doc["sha256"],records))
                group["_source_bindings"][key]=binding
            self.store.put("operational","learning_material_exclusions",
                           {"kind":"learning_material_exclusions",
                            "exclusions":exclusions,"documents":len(docs),
                            "groups":len(groups)})
            self.cached=stamp,groups
            return groups

    def require_sources(self,group):
        """Reauthorize exact file selections; testimony never authorizes a split."""
        from .independent_material import reserved, usable
        ticket = group.get("_independent_ticket")
        required_docs = {}
        if ticket:
            if not usable(self.store, ticket):
                raise ReadDenied("independent_material_unavailable")
            required_docs = reserved(self.store, ticket)["documents"]
        bindings=group.get("_source_bindings",{})
        reports=set(group.get("human_training_ids",()))
        keys=set()
        for split in ("training","holdout","replay"):
            if len(group[split])>4:
                raise ReadDenied("selected_dataset_access_changed")
            if ticket and [(key, sha) for key, sha, _ in group[split]] != [
                    (required_docs[split]["id"], required_docs[split]["sha"])]:
                raise ReadDenied("independent_split_binding_changed")
            for key,sha,_ in group[split]:
                if split=="training" and key in reports and key not in bindings:
                    continue  # Session explicitly revalidates these owner report receipts.
                record=self.store.get("observed_documents",key,{})
                if (key not in bindings or record.get("id")!=key or record.get("status")!="complete"
                        or record.get("sha256")!=sha or indexed_stamp(self.store,record)!=bindings[key]):
                    raise ReadDenied("selected_dataset_access_changed")
                keys.add(key)
        if not keys or keys!=set(bindings):
            raise ReadDenied("selected_dataset_access_changed")

    def _contexts(self):
        for key, row in self.store.rows("inquiry_threads", 20):
            if row.get("state") not in {"awaiting_evidence", "reviewed", "failed"} or row.get("skill_application"):
                continue
            result = row.get("result") or {}
            if result.get("status") == "measured" and result.get("consistent") is not False and not row.get("next_question"):
                continue
            yield "inquiry_threads", key, {"aim": row.get("next_question") or row.get("question") or row.get("hypothesis", ""),
                "hypothesis": row.get("hypothesis",""), "outcome": result.get("reason") or row.get("reason") or "hypothesis_mismatch",
                "method": row.get("selected_method"), "check_result": result.get("status"),
                "refs": [r.get("document_id") for r in row.get("refs", [])[:8] if isinstance(r,dict)], "goals":[]}
        # Deferred semantic proposals with no dataset are not executable, but
        # their verified experience can justify a bounded diagnosis.
        for key,row in self.store.rows("thoughts",24,status="deferred",decision="unbound_experiment"):
            if not row.get("contributions"):
                continue
            known=[ref for ref in row.get("evidence_ids",[])[:8] if
                   (self.store.get("knowledge_claims",ref) or self.store.get("observed_documents",ref) or
                    self.store.get("research_sources",ref) or self.store.get("history",ref))]
            question=row.get("question") or row.get("hypothesis")
            if known and question:
                yield "thoughts",key,{"aim":question,"outcome":"missing_evaluation_target","refs":known,"goals":[]}
        for key, row in self.store.rows("history", 24):
            if (row.get("kind") not in {"research", "learn", "consolidate", "self_evaluate"}
                    or row.get("skill_application") or row.get("error") or row.get("gain", 1) >= .25
                    or not row.get("hypothesis") or not (row.get("goal_ids") or row.get("input_evidence_ids"))):
                continue
            goals=[g.get("description","") for ident in row.get("goal_ids",[])[:3]
                   if (g:=self.store.get("goals", ident))]
            yield "history", key, {"aim": row["hypothesis"], "outcome": "limited_gain",
                "gain": row["gain"] if "gain" in row else None, "goals": goals,
                "refs": row.get("input_evidence_ids",[])[:8]}

    def has_unfinished(self):
        return any(row.get("state") in {"diagnosing","evaluating","waiting_model"}
                   for _,row in self.store.rows("experience_learning",8))

    def next(self, *, route_ready=None, origin_key=None):
        if monotonic() < self.retry_at:
            return None
        groups = self.tables()
        for table, key, origin in self._contexts():
            if table=="inquiry_threads" and origin_key is None:
                from .inquiry_threads import InquiryThreads
                source=InquiryThreads(self.store,None)
                thread=self.store.get(table,key,{})
                if any(source.extract(ref) for ref in thread.get("refs",[])[:5]):
                    continue  # This inquiry now has one integrated decision, not two competing diagnoses.
            if (origin_key is not None and (table!="inquiry_threads" or key!=origin_key)) or not origin["aim"]:
                continue
            anchor=" ".join([origin["aim"], origin.get("hypothesis",""), *origin["goals"]])[:800]
            matched = []
            for ident, group in groups.items():
                if group.get("_independent_ticket"):
                    continue  # Signed research material is scoped to its admitting session.
                title = group["spec"]["context"] + " " + group["spec"]["criterion"]
                linked = bool(set(origin["refs"]) & {key for key,_,_ in group["training"]})
                affinity = related(anchor,title)
                if linked or affinity >= .24:
                    matched.append((ident, group, int(linked)+affinity))
            matched = sorted(matched, key=lambda m:(-m[2], m[0]))[:4]
            fingerprint = digest([table, key, origin, [[i, sorted(h for split in ("training","holdout","replay")
                         for _,h,_ in g[split])] for i,g,_ in matched]])
            row = self.store.get("experience_learning", fingerprint, {})
            if row.get("state") in {"classified","deferred_independent","rejected","applied","adopted","failed","access_unavailable"}:
                continue
            if row.get("state") == "waiting_model":
                if row.get("reason")=="no_viable_route" and route_ready is not None:
                    if not route_ready:
                        continue
                elif elapsed(row["at"]) < 120:
                    continue
            recent = self.store.rows("experience_learning", 24, origin_id=key)
            if not row and len(recent) >= 3:
                continue
            return ({**row, "id":fingerprint, "origin_table":table, "origin_id":key,
                     "question":origin["aim"][:260]}, origin, {f"D{n}":(i,g) for n,(i,g,_) in enumerate(matched,1)})
        return None

    def _examples(self, group):
        entries = {}
        all_inputs = set()
        provenance = {}
        for split in ("training","holdout","replay"):
            files = group[split]
            if not files:
                raise ValueError("missing_" + split)
            if len(files) > 4:
                raise ValueError("too_many_source_files")
            provenance[split]=[({"report_event_id":key,"content_digest":sha,"status":"reported_not_verified"}
                if split=="training" and key in group.get("human_training_ids",())
                else {"document_id":key,"sha256":sha}) for key,sha,_ in files]
            pairs = [pair for _,_,records in files for pair in records]
            if len(pairs) > 36:
                raise ValueError("too_many_examples")
            keys=[input_key(pair[0]) for pair in pairs]
            if all_inputs.intersection(keys) or len(set(keys))!=len(keys):
                raise ValueError("overlapping_or_duplicate_inputs")
            all_inputs.update(keys)
            entries[split]=pairs
        return entries, provenance

    async def run(self, item, *, experience=(), diagnosis=None, component=None, rejected_programs=()):
        row, origin, choices = item
        self.retry_at = monotonic() + 12
        request = diagnosis[2] if diagnosis else uid()
        row = self._save(row, "diagnosing", request_id=request, reason="model_assessing_activity_result")
        from . import experience_context as shared
        supplied={}
        try:
            # Recheck choices at the model boundary, before any approved
            # dataset description can enter a new request.
            with self.store.transaction():
                filtered={}
                for label,value in choices.items():
                    try:
                        self.require_sources(value[1])
                    except ReadDenied:
                        continue
                    filtered[label]=value
            if diagnosis and choices and not filtered:
                return self._save(row,"access_unavailable",reason="selected_dataset_access_changed")
            choices=filtered
            if diagnosis:
                plan, model, _ = diagnosis
            else:
                contract=DECISION
                guidance=""
                composite_candidates=[]
                untrodden_map=None
                if not choices and getattr(getattr(getattr(self,"app",None),"daily",None),"protected_training",None):
                    from .learning_flow import composite_candidates as _cc
                    from .learning_flow import (
                        proposal_return_reason, single_reason_burden,
                        single_reason_guide)
                    from .learning_flow import untrodden_map as _um
                    composite_candidates=_cc(self.store)
                    untrodden_map=_um(self.store)
                    _burden=single_reason_burden(
                        self.store, {"id": "", "journal": []})
                    _return_reason=proposal_return_reason(
                        self.store, {"id": "", "journal": []})
                    from .session import LEARNING_BRIEF
                    contract=object_schema(**DECISION["properties"],learning_task=LEARNING_BRIEF)
                    from .session_prompt import SUPPLY_GUIDE
                    guidance=("対応資料がない能力不足はlearning_taskに操作、型、採点条件、取得計画を記す。上限dataset64・operation160・criterion160・collection1000・method4000字。新しい学習方式はmethodに書けば候補として保持される（余分な欄があっても落ちない）。"+SUPPLY_GUIDE+
                              "既存スキルを部品として使う複合課題が既定で、候補はcomposite_candidates（criterion_formが書ける形、part_skill_idsに部品ID。候補枠は新しい行為入りが最低2件・既知同士は最大1件で、多段スキルをそのまま部品にした候補も、認定済みスキル2件を部品にしてまだ持っていない行為を含む候補も含む）。untrodden_mapは所有・未獲得・試行済み・失敗形の順位付けなしの地図で、目録にない行為を自分で名指ししてよい（self_named_act欄）。既に持っている能力と同じ形はデータセット名を変えても提案段階で返されるので、行為を変えた違う形を選ぶこと。部品を使わない課題は形が新しくても単体で、single_reasonに提示候補のスキル名を挙げてその複合では解けないことを説明した場合だけ受理される。小操作だけの課題も同じ。正解や評価例は作らない。課題がなければ文字欄は空欄。")
                    guidance+=single_reason_guide(_burden)
                    if _return_reason:
                        guidance+=("直近の提案返却理由は"
                                   "proposal_return_reasonにある。"
                                   "同じ提案を繰り返さないこと。")
                    if composite_candidates and all(c.get("candidate_kind")=="first_capability" for c in composite_candidates):
                        guidance+=("ただし今は認定済み部品がなく、composite_candidatesは最初の認定能力を目指す候補である（part_skill_idsは空、複合の主張ではない）。暫定スキルを部品に挙げても複合にはならない。その形で提案する場合は単体として、single_reasonに認定済み部品がないため複合として解けないことを候補のcriterion_formを挙げて説明すること。")
                plan, model = await self.deliberation.infer("経験からの学習課題",
                    "結果が伸びない理由を区別：information=別資料や追加観測が必要、"
                    "knowledge=既存根拠の理解や統合が不足、capability=再利用可能な操作ができない、unclear=不明。"
                    "capabilityの場合だけ、元の問いを進める操作に合う観測済み例のIDを一つ選び、"
                    "必要な操作をtaskに書く。適合なしはdatasetを空欄。事実や正解を推定で補わない。"+guidance,
                    {"experience":{k:v for k,v in origin.items() if k!="refs"},
                     **({"related_experience":[{**shared.describe(r),"id":r["id"]} for r in experience[:2]]} if experience else {}),
                     "datasets":[{"id":label, **g["spec"], "sets":[p for p in ("training","holdout","replay") if g[p]]}
                                 for label,(_,g) in choices.items()],
                     **({"composite_candidates": composite_candidates,
                         "untrodden_map": untrodden_map,
                         "single_reason_burden": _burden,
                         **({"proposal_return_reason": _return_reason}
                            if _return_reason else {})}
                        if guidance else {})},
                    contract, tokens=640 if guidance else 390, timeout=120, report_failure=True, request_id=request, lean_contract=True,
                    # Guidance sections are droppable: the map grows
                    # with tried/failed shapes and must never make
                    # the whole proposal request unrefusable-by-size.
                    packet_budget=Packet(("untrodden_map","composite_candidates",
                                          "related_experience","datasets",
                                          "proposal_return_reason",
                                          "single_reason_burden"),
                                         frozenset(list(choices)[:1])),
                    budget_feedback=supplied)
        except InferenceUnavailable as exc:
            tries=row.get("model_attempts",0)+int(not getattr(exc,"no_viable_route",False))
            return self._save(row,"waiting_model" if tries<2 else "failed", model_attempts=tries,
                              reason="no_viable_route" if getattr(exc,"no_viable_route",False) else type(exc).__name__)
        if not diagnosis:
            sent=supplied.get("packet_ids",{})
            choices={k:v for k,v in choices.items() if k in sent.get("datasets",choices)}
            # Record the candidates this call actually carried
            # (budget packing may have dropped some), so the
            # presentation funnel counts this path too.  Zero
            # presented is recorded as well when this path
            # attempted presentation (guidance set): a closed
            # candidate entrance must not continue silently.
            _sent_candidate_ids=sent.get("composite_candidates") or set()
            _presented=[c for c in composite_candidates
                        if c.get("id") in _sent_candidate_ids]
            if guidance:
                from .learning_flow import record_presentation
                record_presentation(
                    self.store,_presented,session_id=row["id"],
                    stage="experience_diagnosis",
                    generated_count=len(composite_candidates),
                    zero_reason=(
                        None if _presented else
                        "no_candidates_generated"
                        if not composite_candidates else
                        "candidates_omitted_before_presentation"),
                    key="composite-presentation:experience:"+request)
        shared.receipt(self.store,"diagnosis:"+request,"activity",experience,
                       supplied=sent.get("related_experience",set()) if not diagnosis else set(),
                       mode="gap_diagnosis_context")
        gap = plan["gap"]
        label = plan["dataset"]
        row = self._save(row,"classified", gap=gap, model=model, reason=plan["reason"],
                         proposed_task=plan["task"])
        if gap!="capability":
            return row
        if (not choices and not label and getattr(getattr(getattr(self,"app",None),"daily",None),
                                                  "protected_training",None) is not None):
            from .independent_material import experience_request
            brief_errors={}
            ident=experience_request(self.app,row,origin,plan.get("learning_task"),plan["task"],errors=brief_errors)
            return self._save(row,"deferred_independent",independent_request=ident,
                              brief_errors=brief_errors or None,
                              reason="pending_independent_material" if ident else
                              "experience_brief_invalid:" + ",".join(
                                  f"{field}={code}" for field,code in sorted(brief_errors.items()))
                              if brief_errors else "insufficient_public_evidence_or_task")
        if label not in choices or not plan["task"].strip():
            return self._save(row,"rejected", reason="no_grounded_compatible_dataset")
        _, group = choices[label]

        def source_check():
            self.require_sources(group)

        try:
            with self.store.transaction():
                source_check()
                entries, sources = self._examples(group)
            # One experiment per dataset revision, even if multiple overlapping goals suggest it.
            key = task_key(group, entries)
            task = Task(key, task_description(group["spec"]),
                        group["spec"]["input_type"],
                        group["spec"]["output_type"], entries["training"], entries["holdout"])
            task.validate()
        except ReadDenied:
            return self._save(row,"access_unavailable",reason="selected_dataset_access_changed")
        except ValueError as exc:
            return self._save(row,"rejected", reason=str(exc))
        row = self._save(row,"evaluating", reason="isolated_DSL_holdout", task=key, sources=sources,
                         example_counts={k:len(v) for k,v in entries.items()})
        try:
            async with self.lock:
                source_check()
                post_adoption_errors = []
                existing = self.store.get("operational", "learned:" + key,{})
                if existing.get("system_blocked") or str(
                        existing.get("reason", "")).split(":", 1)[0] in {
                        "regression_cases_missing",
                        "protected_regression_unresolved",
                        "regression_worker_error",
                        "evaluation_worker_error"}:
                    # The last run stopped on the system side (missing
                    # regression cases, evaluation worker failure), not
                    # on a candidate verdict: it consumed no attempt
                    # and must not seal the task behind a cached result.
                    existing = {}
                elif existing.get("status") == "rejected" and (
                        existing.get("attempts", 0) < 3
                        or _reopen_after_change(self.store, existing)):
                    # A rejection is not a seal: with new skills, a new
                    # strategy or a larger search the same task may pass.
                    # Attempts stay bounded so holdout is not mined: past
                    # three attempts, only a material change in inherited
                    # skills or learning methods reopens the task, and
                    # only a bounded number of times.
                    if existing.get("attempts", 0) >= 3:
                        self.store.put("operational", "learned:" + key, {
                            **existing,
                            "reopen_count": existing.get("reopen_count", 0) + 1,
                            "capability_fingerprint":
                                capability_fingerprint(self.store)})
                    existing = {}
                ticket = group.get("_independent_ticket")
                inherited_before = self.evolution.inherited() if ticket and not existing else {}
                origin_id=row.get("origin_id")
                from_session=(row.get("origin_table")=="operational" and isinstance(origin_id,str)
                              and origin_id.startswith("cognition-session:"))
                protected_dispatch = False
                if not existing:
                    kwargs={}
                    if from_session:
                        caller=self.store.get("operational",origin_id,{})
                        attempt={"id":uid(),"owner":row["id"],"parent":origin_id,
                                 "intent":(caller.get("pending") or {}).get("intent")}
                        row={**row,"evaluation_origin":"own_attempt","evaluation_attempt":attempt}
                        with self.store.transaction():
                            self.store.put("experience_learning",row["id"],row)
                            if not group.get("human_training_ids"):
                                from .ordinary_learning_nomination import capture
                                nominated=capture(self.store,task,attempt,sources)
                                if nominated is not None:
                                    row={**row,"ordinary_learning_nomination":nominated}
                                    self.store.put("experience_learning",row["id"],row)
                        kwargs={"cognition_origin":origin_id,"experience_attempt":attempt}
                    # Bind only already-admitted observed split provenance. The
                    # trusted dispatch hook is absent from ordinary startup.
                    if (getattr(self.evolution, "_trusted_typed_nomination", None) is not None
                            and not group.get("human_training_ids")):
                        kwargs["_typed_scope_ref"] = digest(["typed-observed-task/1", key, sources])
                    scope = kwargs.get("_typed_scope_ref")
                    runner = self._protected_paired_acquisition
                    if runner is not None and from_session and scope is not None:
                        if component or rejected_programs:
                            # This comparator freezes only the ordinary unmodified
                            # acquisition. Do not suppress a different research plan
                            # (such as an explicit skill combination) to fit it.
                            row={**row,"paired_attribution":"unmeasured_distinct_plan"}
                            self.store.put("experience_learning",row["id"],row)
                        else:
                            result = await runner(task, attempt, task_scope=scope, source_check=source_check)
                            if result is PAIRED_OUTSIDE_SCOPE or result is PAIRED_CAPTURE_SPENT:
                                kind=("unmeasured_capture_spent" if result is PAIRED_CAPTURE_SPENT
                                      else "unmeasured_outside_scope")
                                row={**row,"paired_attribution":kind}
                                self.store.put("experience_learning",row["id"],row)
                            else:
                                protected_dispatch=True
                    if not protected_dispatch:
                        # Certified parts named when the originating
                        # proposal was accepted, read back from its
                        # session journal so execution binds the
                        # same parts the composite claim rests on.
                        part_skill_ids = []
                        if from_session:
                            from .learning_flow import intended_part_skill_ids
                            part_skill_ids = intended_part_skill_ids(
                                self.store,
                                self.store.get("operational", origin_id, {}),
                                group.get("spec"))
                        result = await self.evolution.improve(task,source_check=source_check,
                            part_skill_ids=part_skill_ids,
                            **({"component":component} if from_session and component else {}),
                            **({"rejected_programs":rejected_programs} if from_session and rejected_programs else {}),**kwargs)
                else:
                    if from_session:
                        row={**row,"evaluation_origin":"cached","evaluation_attempt":None}
                        self.store.put("experience_learning",row["id"],row)
                    result = existing
                try:
                    source_check()
                except ReadDenied as exc:
                    if result.get("status") != "adopted":
                        raise
                    # Adoption already committed; a source authority
                    # change afterwards is post-adoption bookkeeping.
                    post_adoption_errors.append(
                        {"stage": "post_adoption_source_check",
                         "error_type": type(exc).__name__,
                         "message": str(exc)[:200]})
                # Keep prior results for non-session legacy summaries. A new
                # session attempt never presents old task-key matches as its
                # own experiments, even if search produced no new candidate.
                if from_session:
                    actual_attempt = row.get("evaluation_attempt")
                    observed = self._evaluation(key, attempt=actual_attempt) if actual_attempt else []
                    signal = (result.get("ordinary_candidate_evaluated")
                              if actual_attempt and not protected_dispatch else None)
                    if signal is False and not observed:
                        row = {**row,"evaluation_work":"no_candidate_evaluated"}
                else:
                    observed = self._evaluation(key)
                current_score = (result.get("holdout_score")
                                 if not from_session or observed or result.get("inherited_holdout") else None)
                # Baseline/claim travel with the result; on a cached
                # result, recover them from the recorded learning row
                # for this task instead of dropping the distinction.
                baseline_record = result.get("model_baseline")
                claim_record = result.get("capability_claim")
                if baseline_record is None:
                    for _, prior in self.store.rows("learning_results", 24,
                                                    task=key):
                        if prior.get("model_baseline") is not None:
                            baseline_record = prior["model_baseline"]
                            claim_record = prior.get("capability_claim")
                            break
                baseline_row = ({"model_baseline": baseline_record,
                                 "capability_claim": claim_record}
                                if baseline_record is not None else {})
                skill = next((s for ident in reversed(self.store.genome()["inherited_skill_ids"])
                              if (s:=self.store.get("skills",ident,{})).get("task")==key), None)
                if result["status"] != "adopted" or not skill:
                    # An inherited capability already solving the same examples is not newly acquired.
                    fallback = ("cached_learning_result_not_remeasured" if from_session and existing else
                                "no_candidate_reached_independent_evaluation" if row.get("evaluation_work") else
                                "holdout_or_regression_failed")
                    return self._save(row,"rejected", reason=result.get("reason",fallback),
                                      **baseline_row,
                                      holdout_score=current_score, evaluation=observed,
                                      inherited_holdout=result.get("inherited_holdout") if not existing else None,
                                      acquisition_method_trial=result.get("acquisition_method_trial"),
                                      **({"component_revision":result["component_revision"]} if "component_revision" in result else {}),
                                      **({k:result[k] for k in ("summary","skill_precheck","used_skills",
                                          "covered_skill_names","composite_candidate",
                                          "part_binding","part_claim",
                                          "evaluation_errors","system_blocked","candidate_rejections",
                                          "regression_repair","regression_gate","exploration",
                                          "failure_side","deadline_blocked",
                                          "worker_diagnostics") if result.get(k)}))
                # Adoption is already committed at this point.
                # Contribution measurement and replay are post-adoption
                # bookkeeping: their failure is recorded separately and
                # must never turn an adopted skill into a failed run.
                # (post_adoption_errors may already hold a
                # post-commit source-check failure.)
                detail_row = {
                    **baseline_row,
                    "holdout_score": current_score,
                    "evaluation": observed,
                    "acquisition_method_trial":
                        result.get("acquisition_method_trial"),
                    **({"part_binding": result["part_binding"]}
                       if result.get("part_binding") else {}),
                    **({"part_claim": result["part_claim"]}
                       if result.get("part_claim") else {}),
                    **({"component_revision": result["component_revision"]}
                       if "component_revision" in result else {}),
                    **({"worker_diagnostics": result["worker_diagnostics"]}
                       if result.get("worker_diagnostics") else {}),
                }
                if ticket and not existing:
                    from .independent_material import reserved
                    from ..learning.daily_growth import assess
                    try:
                        row = self._save(row, "replaying", skill_id=skill["id"], reason="independent_adoption_committed")
                        proof = await assess(self, task, reserved(self.store, ticket), inherited_before, skill, source_check)
                        row = {**row, "daily_growth_attribution": proof}
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        post_adoption_errors.append(
                            {"stage": "contribution_assessment",
                             "error_type": type(exc).__name__,
                             "message": str(exc)[:200]})
                try:
                    row = self._save(
                        row, "replaying", skill_id=skill["id"],
                        reason="holdout_and_regression_passed", **detail_row,
                        **({"post_adoption_errors": post_adoption_errors}
                           if post_adoption_errors else {}))
                    applied = [self.evolution.apply(skill["id"], pair[0])
                               for pair in entries["replay"]]
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    post_adoption_errors.append(
                        {"stage": "replay",
                         "error_type": type(exc).__name__,
                         "message": str(exc)[:200]})
                    return self._save(
                        row, "adopted", skill_id=skill["id"],
                        reason="adopted_post_processing_failed",
                        **detail_row,
                        post_adoption_errors=post_adoption_errors)
        except asyncio.CancelledError:
            self._save(row,"interrupted",reason="experiment_cancelled")
            raise
        except ReadDenied:
            return self._save(row,"access_unavailable",reason="selected_dataset_access_changed")
        except (ValueError, LookupError, RuntimeError, ArithmeticError, TimeoutError) as exc:
            return self._save(row,"failed", reason=type(exc).__name__,
                              failure_detail={"type":type(exc).__name__,
                                              "message":str(exc)[:300],
                                              "worker_diagnostics":
                                                  getattr(exc,"worker_diagnostics",None)
                                                  or getattr(exc,"diagnostics",None) or []})
        origin_row = self.store.get(row["origin_table"],row["origin_id"],{})
        if not origin_row:
            return self._save(row,"adopted",reason="origin_not_available_for_replay",
                              **detail_row,
                              **({"post_adoption_errors": post_adoption_errors}
                                 if post_adoption_errors else {}))
        result={"skill_id":skill["id"],"outputs":[r["output"] for r in applied],"steps":sum(r["steps"] for r in applied),
                "status":"provisional","scope":"local_replay_unlabelled","experience_id":row["id"],
                "criterion": group["spec"]["criterion"], "sources":sources["replay"]}
        try:
            with self.store.local_experience(), self.store.transaction():
                source_check()
                self.store.put(row["origin_table"],row["origin_id"],{**origin_row,"skill_application":result})
                return self._save(row,"applied",reason="replayed_origin_operation_unverified", result=result,
                                  **detail_row,
                                  **({"post_adoption_errors": post_adoption_errors}
                                     if post_adoption_errors else {}))
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            # The skill is adopted and replayed; failing to write the
            # application back to the origin is post-adoption
            # bookkeeping, not a learning failure.
            post_adoption_errors.append(
                {"stage": "origin_writeback",
                 "error_type": type(exc).__name__,
                 "message": str(exc)[:200]})
            return self._save(row,"adopted",skill_id=skill["id"],
                              reason="adopted_post_processing_failed",
                              result=result, **detail_row,
                              post_adoption_errors=post_adoption_errors)

    def _evaluation(self,key, *, attempt=None):
        found = []
        for _, candidate in self.store.rows("evolution_candidates",8,target_capability=key):
            for eid in candidate.get("experiment_ids",[]):
                e = self.store.get("experiments",eid)
                if not e:
                    continue
                if attempt is not None:
                    seal = self.store.get("operational","isolated-learning-check:"+eid,{})
                    if (seal.get("parent_attempt") != attempt or seal.get("archive_task") != key
                            or seal.get("experiment_hash") != digest(e)
                            or seal.get("program_hash") != digest(candidate.get("proposed_structure",{}))):
                        continue
                found.append({"id":eid,"score":e.get("score"),"passed":e.get("passed"),
                              "repeatable":e.get("repeatable")})
        return found
