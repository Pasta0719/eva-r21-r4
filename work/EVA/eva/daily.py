"""Windows desktop operating profile and public research ingress.

Ingress is material returning from the public lane.  The one outbound
addition is the intent queue (``public/intents.json``): EVA's own
goal/gap/question/search_query, but only for intents verified here as
public-origin (see ``eva.research.public_intent``).  Dialogue/private
intents stay on the dialogue search path and evaluation-vault
intents never enter the queue.
"""
from __future__ import annotations

import asyncio
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import time

import psutil

from .kernel import CognitiveEvent, digest, elapsed, now, uid
from .lifecycle import LifecycleLog
from .research import SENTENCE
from .research import public_intent, reranker, reranker_review
from .research.public_lane import (DEFAULT_PROVIDERS, DEFAULT_WEB_FRONTEND, PROVIDERS,
                                   material_id, provider_state, publish, read, source_url)

LAMQ = "daily-lamq"
URL = "http://127.0.0.1:8000/v1"
MODEL = "qwen4-35b-a3b"
VOICE = (
    "丁寧だけど堅すぎない、声に出して自然な日本語で話してください。一人称は必要なときに「わたし」。"
    "会話の続きとして、相手の聞いたことから答えます。依頼の言い直し、接客調の前置き、毎回の逆質問はしません。"
    "短い確認は一、二文で。説明を求められたら必要なだけ、順を追って話します。"
    "自分の意見は意見として述べ、見聞きしていない経験や実行していないことは語りません。"
    "相手が会話で予定を訂正したら、訂正後の内容を一言で受け取ります。確認を求められたら今の内容だけを答えます。"
    "予定の訂正は相手から聞いた話です。手続きや記録を変更したとは述べません。聞かれていない操作の説明も省きます。"
    "相手の発言、資料の主張、自分で確認したことは混同しません。"
    "記録は確認のために使い、聞かれていない世代・件数・内部ログ・識別子・技術的な制約一覧を並べません。"
    "できないことがあれば、相手が頼んだことに関係する制約だけを自然に伝えます。"
    "日常の返事では見出しや箇条書き、根拠欄は作りません。固有名詞や引用を除き日本語で話します。"
)
RECENT = re.compile(r"最近.{0,8}(?:研究|調査|公開資料)|(?:研究|調査)で.{0,8}(?:何か|何を).{0,8}(?:分か|見つけ)", re.I)


def _human_learning_counts(store):
    """Human-style learning ledger counts for the status line.

    Exception-safe: a ledger problem must never break status.
    """
    try:
        from . import human_learning
        return human_learning.status_counts(store)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"[:200]}


@contextmanager
def _section(app, label):
    """Name a synchronous stretch for the GUI wait display, if the
    app carries the marker (test doubles may not)."""
    section = getattr(app, "sync_section", None)
    with section(label) if section is not None else nullcontext():
        yield
LATIN_WORDS = re.compile(r"\b[a-z][a-z]{2,}\b")


def spoken_language(text, reference=""):
    from .cognition.continuity import japanese_prose
    if not japanese_prose(text):
        return False
    prose = re.sub(r"[「『「][^」』\n]{1,180}[」』]|https?://\S+|\x60[^\x60\n]+\x60", "", text)
    allowed = set(LATIN_WORDS.findall(reference.casefold()))
    return not (set(LATIN_WORDS.findall(prose)) - allowed)


def dialogue_sources(store, query):
    from .cognition.proposal_checks import source_terms
    from .cognition.research_origin import excerpts, source

    terms = source_terms(query)
    recent = RECENT.search(query)
    ranked = []
    for key, _ in store.rows("research_sources", 60, daily_public=True):
        if row := source(store, key):
            cited_terms = source_terms(row["title"] + " " + row.get("query", ""))
            overlap = len(terms & cited_terms)
            if overlap >= 2:
                ranked.append((overlap, key, row["claim_ids"]))
            elif recent:
                ranked.append((0, key, row["claim_ids"]))
    ranked.sort(key=lambda item: -item[0])
    matching = [item for item in ranked if item[0]]
    selected = (matching or ranked)[:3]
    return excerpts(store, [key for _, key, _ in selected], query,
                    claim_ids=[claim for _, _, ids in selected for claim in ids], limit=3)



def evaluation_status_messages(evaluation):
    """Plain-language problems for the evaluation supply state.

    Says what is stopped and what still proceeds, instead of a bare
    reason code.  Available/absent records produce no message, so a
    recovered state disappears from the screen.
    """
    if not isinstance(evaluation, dict):
        return []
    messages = []
    exposure = evaluation.get("exposure")
    if isinstance(exposure, dict) and exposure.get("status") == "unavailable":
        reason = str(exposure.get("reason") or "")
        detail = reason.removeprefix("evaluation_exposure_incomplete:")
        if detail == "wire_no_calls_in_epoch":
            why = "新しい記録期間が始まったばかりで、次のモデル呼び出しで自動で回復します"
        elif detail.startswith("wire_capture_gap"):
            why = "モデル入力の記録漏れがあったため、次のモデル呼び出しから新しい記録期間で自動で回復します"
        elif detail.startswith("evaluation_exposure_inventory_incomplete"):
            why = "読めない文書記録が1件あり、見ていないことの確認が終わりません"
        elif detail in {"wire_unavailable", "wire_identity_mismatch",
                        "wire_db_unopenable", "wire_path_symlink",
                        "wire_exists_for_fresh_profile"}:
            why = "モデル入力の記録を開けていません"
        else:
            why = "見ていないことの確認が終わっていません"
        pending = exposure.get("pending")
        count = f"{pending}件の" if isinstance(pending, int) and pending else ""
        messages.append(
            f"新しい評価資料の作成が止まっています（{count}依頼待ち）。"
            f"{why}。会話と既にある資料での学習は進みます（{detail}）")
    ingress = evaluation.get("ingress")
    if isinstance(ingress, dict) and ingress.get("status") in {
            "unavailable", "rejected_or_unavailable"}:
        reason = str(ingress.get("reason") or "")
        if reason == "evaluation_exposure_incomplete":
            # Legacy record from before exposure had its own key; the
            # exposure message above (or its absence) is the current
            # state, so never show this stale form.
            pass
        elif reason in {"documents_incomplete", "document_mismatch"}:
            messages.append(
                "届いた評価資料の取り込みが終わっていません。"
                "自動で再試行します。会話と学習は進みます"
                f"（{reason}）")
        else:
            messages.append(
                "評価資料の受領で失敗があり、自動で再試行します。"
                f"会話と学習は進みます（{reason}）")
    return messages


def reranker_status_messages(public):
    """Visible reranker state: unavailable judging and held reviews.

    Unavailable never fills an intent, so its presence must be
    readable on screen -- what is stopped (intent filling) and what
    continues (accumulation, association discovery) -- not a silent
    stall.  Boundary reviews waiting for EVA are shown with counts.
    """
    if not isinstance(public, dict):
        return []
    messages = []
    state = public.get("reranker")
    if isinstance(state, dict) and state.get("state") in {
            "unavailable", "unconfigured"}:
        messages.append(
            "関連判定（リランカー）が使えないため、検索意図の充足は"
            "保留されています。資料の蓄積と連想検索は続きます"
            f"（{state.get('reason') or state.get('state')}）")
    review = public.get("reranker_review")
    if isinstance(review, dict):
        if review.get("pending"):
            messages.append(
                f"境界資料{review['pending']}件がEVAの関連判定待ちです"
                "（判定までは充足になりません）")
        if review.get("overflow"):
            messages.append(
                f"境界資料{review['overflow']}件は判定待ち上限のため"
                "空きが出たらスコア順に判定待ちへ回ります"
                "（充足には使われていません）")
        if review.get("expired_24h"):
            messages.append(
                f"境界資料{review['expired_24h']}件は判定されずに"
                "期限切れになりました（直近24時間、充足には"
                "使われていません）")
    return messages

def profile(directory):
    marker = directory / "daily-profile.json"
    if read(marker) == {"format": "eva-daily/1"}:
        return
    if any(directory.iterdir()):
        raise PermissionError("通常稼働版には新しい保存先を指定してください。既存の保存領域は利用しません。")
    publish(marker, {"format": "eva-daily/1"})


def resolve_input_channels(public_providers=None, web_frontend=None):
    """Resolve the public input channels for a daily start.

    No explicit provider list means every channel is open (Crossref,
    Wikipedia, arXiv and general Web search); an explicit list is the
    owner's narrowing and wins as-is. Web search defaults to the
    DuckDuckGo-led search chain when none is named. This only resolves configuration:
    whether anything is fetched still depends on the public-research
    permission, and queries are derived from public material only.
    """
    providers = tuple(dict.fromkeys(public_providers or DEFAULT_PROVIDERS))
    if any(name not in PROVIDERS for name in providers):
        raise ValueError("許可されていない公開資料の提供元です。")
    if "Web" in providers:
        if len(providers) == 1:
            raise ValueError("Web検索は検索語の出典として既存の公開資料提供元を一つ併用してください。")
        frontend = web_frontend or DEFAULT_WEB_FRONTEND
        from .research.browser_web import search_url
        search_url(frontend, "configuration check")
    elif web_frontend is not None:
        raise ValueError("Web検索を有効にせず検索先を指定することはできません。")
    else:
        frontend = None
    return providers, frontend


class Daily:
    def __init__(self, directory, *, authorize_public=False, evaluation_inbox=None, evaluation_signer=None,
                 public_providers=None, fresh_profile=False, protected_training_inbox=None, web_frontend=None,
                 approved_learning_revision=None):
        self.directory = Path(directory)
        self.public = self.directory / "public"
        self.public.mkdir(exist_ok=True)
        self.authorize_public = authorize_public
        self.public_providers, self.web_frontend = resolve_input_channels(
            public_providers, web_frontend)
        from .research.jma_dialogue import ForecastReader
        self.dialogue_forecast = ForecastReader()
        self.instance = uid()
        # Append-only start/stop/exit record for this profile.
        # Creating the object writes nothing; run_gui records the
        # start (after classifying the previous exit) so offline
        # tools and tests constructing Daily stay side-effect free.
        self.lifecycle = LifecycleLog(self.directory, self.instance)
        self.epoch = None
        self.worker = None
        self.restart_after = 0.
        self.backup_status = "not_attempted"
        self.backup_at = None
        self.backup_failures = 0
        self.backup_error = None
        self.loop_errors = {}
        self.selfcheck_state = None
        self._forecast_warmed = False
        self._intent_published_at = 0.
        self._intent_epoch = None
        if protected_training_inbox is not None and evaluation_inbox is not None:
            raise ValueError("評価用データ受領と学習用データ専用受領は併用できません。")
        self.inbox = None
        self.protected_training = None
        if protected_training_inbox is not None:
            from .cognition.daily_training_nomination import TrainingInbox
            self.protected_training = TrainingInbox(protected_training_inbox, evaluation_signer)
            (self.directory / "evaluation-nominations").mkdir(exist_ok=True)
        self.fresh_profile = fresh_profile
        if protected_training_inbox is not None and approved_learning_revision is not None:
            raise ValueError("保護付き評価のプロファイルでは学習器の試験版を適用できません。")
        self.approved_learning_revision = approved_learning_revision
        self.wire = None
        if evaluation_inbox is not None:
            from .cognition.independent_material import Inbox
            self.inbox = Inbox(evaluation_inbox, evaluation_signer)

    def configure(self, app):
        store = app.store
        # A profile that might already contain raw evaluation rows cannot
        # be declared protected by changing CLI flags. Pin the mode and
        # training authority at first configuration of this separate profile.
        protected_mode = self.protected_training is not None
        protected_marker = "daily-protected-training-profile"
        configured_profile = store.get("operational", protected_marker)
        marker = ({"format": "eva-daily-protected-training-profile/1",
                   "training_signer": self.protected_training.signer} if protected_mode else None)
        if (configured_profile is not None and configured_profile != marker
                or protected_mode and configured_profile is None and
                (not self.fresh_profile or store.get("operational", "daily-configured"))):
            raise PermissionError("学習用資料専用モードには、同じ署名公開鍵と専用プロファイルが必要です。")
        if protected_mode and hasattr(app,"experience_learning"):
            app.experience_learning.app=app
        app.evolution.approved_learning_revision = self.approved_learning_revision
        if marker is not None and configured_profile is None:
            store.put("operational", protected_marker, marker)
        from .cognition.daily_wire_exposure import WireExposure
        path = self.directory / "evaluation-wire.sqlite"
        if self.inbox is not None or self.protected_training is not None or path.exists():
            try:
                self.wire = WireExposure(path, store.identity()["id"], fresh=self.fresh_profile)
            except (sqlite3.Error, OSError):
                self.wire = None
            if self.wire is not None:
                app.registry.before_request = self.wire.before_request
        store.daily_memory_budget = min(128, max(4, app.resources.budget().storage_limit_mib // 4)) * 1024**2
        store.daily_index_bytes = None
        app.router.foreground_endpoint_priority = True
        app.registry.report_local_recovery = True
        store.db.execute("CREATE INDEX IF NOT EXISTS daily_episode_date ON episodes("
                         "json_extract(body,'$.kind'),json_extract(body,'$.timestamp'))")
        store.db.execute("CREATE INDEX IF NOT EXISTS daily_episode_reply ON episodes("
                         "json_extract(body,'$.provenance.conversation_event'))")
        if not store.get("operational", "daily-configured"):
            with store.transaction():
                for key, old in store.rows("intelligence_backends"):
                    store.put("intelligence_backends", key, {**old, "enabled": False})
                app.registry.configure("compatible", URL, key=LAMQ, schema_format="prompt",
                                       reasoning_effort="low", generation_timeout=240, generation_tokens=6144)
                route = digest([LAMQ, MODEL])
                store.put("operational", "inference", {"auto": False, "routes": dict.fromkeys(
                    ("chat", "think", "extract", "research"), route)})
                app.configure(tray=True)
                store.put("operational", "daily-configured", {"at": now()})
                with store.local_experience():
                    store.episode("observation", f"通常稼働を開始しました。現在の世代は第{store.genome()['generation']}世代です。"
                                  f"自己同一性の照合結果は{store.self_state()['status']}です。",
                                  {"origin": "native_runtime", "individual": store.identity()["id"]})
        # Availability is measured per process. A cached online flag can race
        # the first dialogue after a cold restart while no backend is ready yet.
        with store.transaction():
            store.put("operational", "daily-protected-training-authority",
                      {"signer": self.protected_training.signer if self.protected_training else None})
            store.put("operational", "daily-evaluation-authority",
                      {"signer": self.inbox.signer if self.inbox else None})
            from .intelligence import daily_models
            daily_models.configure(app)
            if backend := store.get("intelligence_backends", LAMQ):
                store.put("intelligence_backends", LAMQ, {**backend, "status": "unknown"})
            for key, model in store.rows("model_registry", 60, backend_id=LAMQ):
                store.put("model_registry", key, {**model, "availability": False})
        if self.authorize_public:
            web = store.get("permissions", "web", {})
            store.put("permissions", "web", {**web, "enabled": True})

    def permit(self, enabled):
        if bool(self.epoch) != enabled:
            self.epoch = uid() if enabled else None
            publish(self.public / "permission.json", {"epoch": self.epoch, "providers": self.public_providers})
            if not enabled:
                # Revocation empties the queue too: no intent may be
                # searched under a grant that no longer exists.
                publish(self.public / public_intent.QUEUE_FILE,
                        {"format": public_intent.FORMAT, "epoch": None,
                         "intents": []})
                self._intent_epoch = None

    # -- purposeful public intents -------------------------------------
    # Producer side of eva.research.public_intent.  Classification is
    # fail-closed and needs positive public evidence, not merely the
    # absence of a private flag: a thought/session/question flows
    # only when it is explicitly non-private AND tied to material the
    # public lane itself fetched (daily_public research_sources).
    # Dialogue-derived and evaluation-vault material cannot produce
    # that tie, so it stays off this queue by construction.

    def _public_source(self, store, key):
        if not isinstance(key, str):
            return None
        row = store.get("research_sources", key, {})
        if row.get("daily_public") is True and row.get("private") is not True \
                and not row.get("_local_experience") \
                and isinstance(row.get("url"), str) \
                and row["url"].startswith("https://"):
            return row
        return None

    def _public_event_sources(self, store, event):
        """Public source ids behind a research event, or []."""
        if not isinstance(event, dict) or event.get("source") != "research" \
                or event.get("event_type") not in {
                    "research_followup", "research_result"} \
                or event.get("_local_experience"):
            return []
        provenance = event.get("provenance") or {}
        if provenance.get("private") or provenance.get("local_document"):
            return []
        content = event.get("content") or {}
        ids = [*(content.get("source_ids") or []),
               *(event.get("related_memory_ids") or [])]
        return [key for key in dict.fromkeys(ids)
                if self._public_source(store, key)]

    def _intent_candidate(self, store, *, origin, query, target, gap,
                          question, goal, priority, source_ids):
        intent = public_intent.make_intent(
            origin=origin, query=query or "", target=target or "",
            gap=gap or "", question=question or "", goal=goal or "",
            created_at=0)
        if intent is None:
            return None
        return {"priority": priority if isinstance(priority, (int, float))
                else 0., "intent": intent,
                "source_ids": list(dict.fromkeys(source_ids))[:6]}

    def _harvest_intent_candidates(self, app):
        store = app.store
        if self.protected_training is not None:
            # Protected/evaluation profile: nothing flows to the
            # public lane from here, ever.
            return []
        from .perception.documents import evaluation_provenance, evaluation_refs
        candidates = []

        def concept_target(ids):
            names = [store.get("concepts", key, {}).get("name")
                     for key in (ids or [])[:2]]
            return " ".join(name for name in names
                            if isinstance(name, str) and name)

        def goals_ok(goal_ids):
            goals = []
            for key in goal_ids or []:
                goal = store.get("goals", key, {})
                if not goal or goal.get("private") is not False \
                        or goal.get("status") == "abandoned":
                    return None
                goals.append(goal)
            return goals

        # 1. EVA's own research/learn thoughts: question and
        #    search_query are already hers; only the wiring was
        #    missing.  Other activities flow only when she wrote a
        #    search_query for them.
        for _key, row in store.rows("thoughts", 120, status="candidate"):
            activity = row.get("proposed_activity")
            if activity not in {"research", "learn"} \
                    and not row.get("search_query"):
                continue
            if row.get("private") is not False:
                continue
            contributions = row.get("contributions") or []
            if any(isinstance(item, dict) and item.get("private")
                   for item in contributions):
                continue
            if evaluation_provenance(store, row.get("provenance")) \
                    or evaluation_refs(store, row.get("evidence_ids")):
                continue
            goals = goals_ok(row.get("goal_ids"))
            if goals is None:
                continue
            source_ids = []
            for key in row.get("evidence_ids") or []:
                if self._public_source(store, key):
                    source_ids.append(key)
                else:
                    claim = store.get("knowledge_claims", key, {})
                    sid = (claim.get("provenance") or {}).get("source_id")
                    if self._public_source(store, sid) \
                            and not (claim.get("provenance") or {}).get("private") \
                            and not claim.get("_local_experience"):
                        source_ids.append(sid)
            for key in row.get("triggering_event_ids") or []:
                source_ids.extend(self._public_event_sources(
                    store, store.get("events", key, {})))
            if not source_ids and row.get("resume_origin") \
                    != "verified_public_question":
                continue
            gap = row.get("missing") or row.get("gap") or next(
                (item.get("missing") or item.get("gap")
                 for item in contributions if isinstance(item, dict)
                 and (item.get("missing") or item.get("gap"))), "")
            target = concept_target(row.get("concept_ids")) or (
                self._public_source(store, source_ids[0]) or {}
            ).get("title", "") if source_ids else concept_target(
                row.get("concept_ids"))
            candidate = self._intent_candidate(
                store,
                origin="public_learning_gap" if activity == "learn"
                else "public_source",
                query=row.get("search_query"),
                target=row.get("target") or target,
                gap=gap or row.get("question"),
                question=row.get("question") or row.get("hypothesis"),
                goal=(goals[0].get("description") if goals
                      else row.get("hypothesis")),
                priority=row.get("priority", 0.), source_ids=source_ids)
            if candidate:
                candidates.append(candidate)

        # 2. Learning sessions seeded by public material whose
        #    reasoning records a gap (learning-material shortage).
        #    Sessions seeded by dialogue, documents or evaluation
        #    material have a different seed table and never match.
        for _key, row in store.rows("operational", 200,
                                    kind="cognition_session"):
            seed = row.get("seed") or {}
            if seed.get("table") != "research_followup" \
                    or row.get("state") not in {"ready", "waiting", "paused"}:
                continue
            reasoning = row.get("reasoning") or {}
            missing = reasoning.get("missing")
            if not missing:
                continue
            source_ids = [key for key in seed.get("origin_source_ids") or []
                          if self._public_source(store, key)]
            event = store.get("events", seed.get("record", ""), {})
            source_ids.extend(self._public_event_sources(store, event))
            if not source_ids or evaluation_refs(store, source_ids):
                continue
            # EVA's own search_query/target from her session plan win
            # over mechanical derivation: a learning-material gap is
            # exactly where she knows what wording would find it.
            candidate = self._intent_candidate(
                store, origin="public_learning_gap",
                query=reasoning.get("search_query") or "",
                target=reasoning.get("target") or seed.get("label") or (
                    self._public_source(store, source_ids[0]) or {}
                ).get("title", ""),
                gap=missing,
                question=reasoning.get("question") or seed.get("label"),
                goal=reasoning.get("goal"), priority=.3,
                source_ids=source_ids)
            if candidate:
                candidates.append(candidate)

        # 3. Unresolved questions EVA wrote on public material.
        #    The templated ingest question and intent-derived
        #    follow-ups are excluded, so title association cannot
        #    launder itself into a purposeful intent and an intent
        #    cannot re-queue itself through its own material.
        workspace = store.get("operational", "workspace", {})
        for item in (workspace.get("unresolved_questions") or [])[-25:]:
            if not isinstance(item, dict) or item.get("resolved_at"):
                continue
            event = store.get("events", item.get("event_id", ""), {})
            content = event.get("content") or {}
            question = item.get("question")
            if content.get("intent_id") or not isinstance(question, str) \
                    or "資料どうしは、条件や結論がどこで一致するか" in question \
                    or question.startswith("取得した公開資料には"):
                continue
            source_ids = self._public_event_sources(store, event)
            goals = goals_ok(item.get("goal_ids"))
            if not source_ids or goals is None:
                continue
            candidate = self._intent_candidate(
                store, origin="public_source",
                query=item.get("search_query") or "",
                target=item.get("target")
                or concept_target(item.get("concept_ids")) or (
                    self._public_source(store, source_ids[0]) or {}
                ).get("title", ""),
                gap=question, question=question,
                goal=goals[0].get("description") if goals else "",
                priority=.1, source_ids=source_ids)
            if candidate:
                candidates.append(candidate)
        return candidates

    @staticmethod
    def _intent_expiry_iso(first_seen):
        return datetime.fromtimestamp(
            first_seen + public_intent.TTL_SECONDS,
            tz=timezone.utc).isoformat()

    def _sweep_intent_registry(self, store, *, candidate_ids, blocked,
                               now_ts):
        """Close registry rows whose origin is gone; park blocked ones.

        Every open (queued/parked) ``public-intent:<id>`` row is
        classified structurally, never by name enumeration:
        * past the designed 7-day lifetime -> ``expired``, whether
          or not it still harvests as a candidate;
        * waiting on a boundary judgement -> ``parked`` (the review
          circuit has its own 24h expiry; this age is not stagnation);
        * still harvesting as a candidate -> stays ``queued``
          (``last_seen`` refreshed at most hourly to bound writes);
        * origin gone (thought no longer a candidate, query rewritten
          to a new id, ...) -> ``orphaned`` after the grace period.
          Orphaned rows are re-receivable if the intent returns.
        Returns the classification counts so the sweep is visible in
        numbers, including the first sweep over a pre-existing backlog.
        """
        counts = {"candidate": 0, "parked": 0, "orphan_grace": 0,
                  "orphaned": 0, "expired": 0, "closed": 0}
        rows = store.db.execute(
            "SELECT id, body FROM operational WHERE id LIKE ? "
            "AND json_extract(body,'$.kind')=?",
            ("public-intent:%", "public_intent")).fetchall()
        for key, body_text in rows:
            try:
                record = json.loads(body_text)
            except (TypeError, ValueError):
                continue
            if not isinstance(record, dict):
                continue
            state = record.get("state")
            if state not in {"queued", "parked"}:
                counts["closed"] += 1
                continue
            intent_id = key[len("public-intent:"):]
            first_seen = record.get("first_seen")
            if not isinstance(first_seen, (int, float)) \
                    or isinstance(first_seen, bool):
                first_seen = now_ts
            expiry = self._intent_expiry_iso(first_seen)
            if now_ts - first_seen > public_intent.TTL_SECONDS:
                store.put("operational", key, {
                    **record, "kind": "public_intent", "state": "expired",
                    "first_seen": first_seen, "expires_at": expiry,
                    "closed_reason": "ttl", "at": now()})
                counts["expired"] += 1
            elif intent_id in blocked:
                counts["parked"] += 1
                if state != "parked" or record.get("expires_at") != expiry:
                    store.put("operational", key, {
                        **record, "kind": "public_intent",
                        "state": "parked", "first_seen": first_seen,
                        "expires_at": expiry, "last_seen": now_ts,
                        "at": now()})
            elif intent_id in candidate_ids:
                counts["candidate"] += 1
                last_seen = record.get("last_seen")
                stale = not isinstance(last_seen, (int, float)) \
                    or now_ts - last_seen >= 3600
                if state != "queued" or stale \
                        or record.get("expires_at") != expiry:
                    store.put("operational", key, {
                        **record, "kind": "public_intent",
                        "state": "queued", "first_seen": first_seen,
                        "expires_at": expiry, "last_seen": now_ts,
                        "at": now()})
            else:
                basis = record.get("last_seen")
                if not isinstance(basis, (int, float)) \
                        or isinstance(basis, bool):
                    basis = first_seen
                if now_ts - basis > public_intent.ORPHAN_GRACE_SECONDS:
                    store.put("operational", key, {
                        **record, "kind": "public_intent",
                        "state": "orphaned", "first_seen": first_seen,
                        "expires_at": expiry,
                        "closed_reason": "origin_gone", "at": now()})
                    counts["orphaned"] += 1
                else:
                    counts["orphan_grace"] += 1
        self._intent_sweep_counts = counts
        return counts

    def harvest_public_intents(self, app, *, now_ts=None):
        """Queued intents in order, registry-filtered.

        The registry (operational ``public-intent:<id>``) pins
        first-seen time for expiry and remembers filled/exhausted
        intents so they are not re-queued; EVA rewriting the query
        or question mints a new id and flows again.  Each harvest
        first sweeps the whole registry (see
        ``_sweep_intent_registry``) so rows whose origin vanished
        close instead of accumulating as permanent queued work.
        """
        now_ts = time.time() if now_ts is None else now_ts
        store = app.store
        # An intent with an unjudged boundary candidate is not
        # re-searched: that only piles up more boundary rows
        # behind the same unmade judgement.  It returns to the
        # queue on verdict or expiry.
        blocked = reranker_review.blocked_intent_ids(
            store, now_ts=now_ts)
        ordered = sorted(self._harvest_intent_candidates(app),
                         key=lambda item: -item["priority"])
        self._sweep_intent_registry(
            store,
            candidate_ids={item["intent"]["id"] for item in ordered},
            blocked=blocked, now_ts=now_ts)
        intents, seen = [], set()
        for candidate in ordered:
            intent = candidate["intent"]
            if intent["id"] in seen or intent["id"] in blocked:
                continue
            seen.add(intent["id"])
            key = "public-intent:" + intent["id"]
            record = store.get("operational", key, {})
            if record.get("state") in {"filled", "exhausted", "expired"}:
                continue
            first_seen = record.get("first_seen")
            if record.get("state") == "orphaned" \
                    or not isinstance(first_seen, (int, float)) \
                    or isinstance(first_seen, bool):
                # First reception, or re-reception after the origin
                # vanished and came back: fresh lifetime.
                first_seen = now_ts
                store.put("operational", key, {
                    "kind": "public_intent", "state": "queued",
                    "first_seen": first_seen, "last_seen": now_ts,
                    "expires_at": self._intent_expiry_iso(first_seen),
                    "origin": intent["origin"],
                    "question": intent["question"],
                    "source_ids": candidate["source_ids"], "at": now()})
            if now_ts - first_seen > public_intent.TTL_SECONDS:
                store.put("operational", key, {
                    **record, "kind": "public_intent", "state": "expired",
                    "first_seen": first_seen,
                    "expires_at": self._intent_expiry_iso(first_seen),
                    "closed_reason": "ttl", "at": now()})
                continue
            intents.append({**intent, "created_at": first_seen,
                            "expires_at": first_seen
                            + public_intent.TTL_SECONDS})
            if len(intents) >= public_intent.MAX_QUEUE:
                break
        return public_intent.dedupe(intents)

    def _intent_feedback(self, app, intents):
        """Repeated-search feedback for exhausted intents.

        When every enabled provider has spent its reformulations
        without new material, the intent leaves the queue and EVA is
        told -- same shape as the dialogue-side repeated-search
        feedback -- so she can rewrite the search_query herself or
        turn the gap into a learning task.  Searching is not banned;
        the identical intent simply stops being re-run.
        """
        if not intents:
            return intents
        attempts = [read(provider_state(self.public, name)).get(
                        "intent_attempts") or {}
                    for name in self.public_providers]
        spent = set(public_intent.exhausted(intents, attempts))
        if not spent:
            return intents
        store = app.store
        for intent in intents:
            if intent["id"] not in spent:
                continue
            key = "public-intent:" + intent["id"]
            record = store.get("operational", key, {})
            if record.get("state") == "exhausted":
                continue
            store.put("operational", key, {
                **record, "kind": "public_intent", "state": "exhausted",
                "at": now()})
            variants = public_intent.query_variants(intent)
            note = (f"前にも調べた: 同じ不足を検索語を変えて"
                    f"{len(variants)}回調べたが新しい公開資料は"
                    f"得られなかった（{' / '.join(variants)}）。"
                    "調べるだけでは不足は減らない。学習準備"
                    "（prepare_learning）で課題にして学ぶか、"
                    "続けるなら新しいsearch_queryを書くこと。")
            source_ids = [sid for sid in record.get("source_ids") or []
                          if self._public_source(store, sid)]
            store.emit(CognitiveEvent(
                "research", "research_followup",
                {"question": intent["question"],
                 "source_ids": source_ids, "claim_ids": [],
                 "intent_id": intent["id"], "intent_feedback": True,
                 "repeat_feedback": note},
                related_memory_ids=source_ids,
                provenance={"public_intent_feedback": intent["id"]}))
        return [intent for intent in intents if intent["id"] not in spent]

    def _generation_gate(self, app, *, now_ts=None, fresh=False):
        """Backlog gate for new inflow generation (2026-12-28).

        Generation outran completion (journal ~119/hour, exits
        1-2/hour): while the deferred backlog or ready queue is
        large, publishing new public intents and ingesting new
        daily-research batches only replaces every drained slot.
        The gate pauses generation, never digestion: existing
        sessions, boundary review and learning keep running, no
        batch is receipted or dropped while gated (ingest simply
        retries next loop), and intents republish once drained.
        Fail-open on any read error: a broken count must not stop
        research forever.
        """
        from .cognition import inference_drain
        now_ts = time.time() if now_ts is None else now_ts
        cached = getattr(self, "_generation_gate_cache", None)
        if not fresh and cached and now_ts - cached[0] < 15:
            return cached[1]
        deferred = ready = 0
        try:
            state = app.store.get(
                "operational", "backlog-backpressure:v1", {}) or {}
            updated = state.get("updated_at")
            fresh = False
            if isinstance(updated, str):
                try:
                    fresh = (now_ts - datetime.fromisoformat(
                        updated.replace("Z", "+00:00")).timestamp()
                        < 600)
                except ValueError:
                    fresh = False
            if fresh:
                deferred = int(state.get("deferred") or 0)
            ready = app.store.db.execute(
                "SELECT count(*) FROM operational "
                "WHERE json_extract(body,'$.kind')='cognition_session' "
                "AND json_extract(body,'$.state')='ready'"
            ).fetchone()[0]
        except Exception:
            return {"gated": False, "deferred": 0, "ready": 0}
        gate = {"gated": inference_drain.generation_gated(
                    deferred, ready),
                "deferred": deferred, "ready": ready}
        self._generation_gate_state = gate
        self._generation_gate_cache = (now_ts, gate)
        return gate

    def publish_public_intents(self, app, *, force=False, now_ts=None):
        """Write the intent queue for the lane (throttled, on change)."""
        now_ts = time.time() if now_ts is None else now_ts
        if not self.epoch or self.protected_training is not None:
            return []
        if self._generation_gate(app, now_ts=now_ts, fresh=force)["gated"]:
            # Publish an empty queue so the lane stops searching
            # new intents while the backlog drains.  Harvest (and
            # its registry sweep/expiry) resumes on ungate.
            queue = {"format": public_intent.FORMAT,
                     "epoch": self.epoch, "intents": []}
            if read(self.public / public_intent.QUEUE_FILE) != queue:
                publish(self.public / public_intent.QUEUE_FILE, queue)
            self._intent_published_at = now_ts
            self._intent_epoch = self.epoch
            return []
        if not force and self._intent_epoch == self.epoch \
                and now_ts - self._intent_published_at < 30:
            return read(self.public / public_intent.QUEUE_FILE).get(
                "intents", [])
        # Boundary reviews past their deadline close without
        # filling; the intent simply keeps searching.
        reranker_review.expire(app.store, now_ts=now_ts)
        reranker_review.promote(app.store, now_ts=now_ts)
        intents = self._intent_feedback(
            app, self.harvest_public_intents(app, now_ts=now_ts))
        queue = {"format": public_intent.FORMAT, "epoch": self.epoch,
                 "intents": intents}
        if read(self.public / public_intent.QUEUE_FILE) != queue:
            publish(self.public / public_intent.QUEUE_FILE, queue)
        self._intent_published_at = now_ts
        self._intent_epoch = self.epoch
        return intents

    def stop_request(self):
        """The stop-file request addressed to this instance, or
        None.  Carries the reason/reason_status, requester and
        caller detail Stop-Daily.ps1 recorded, so the lifecycle
        log can say who asked and why -- or that no reason was
        given (reason_status=not_provided), which never blocks
        the stop itself."""
        request = read(self.directory / "daily-stop.json")
        return request if request.get("instance") == self.instance else None

    def stopped_requested(self):
        return self.stop_request() is not None

    def status(self, app, stage):
        store = app.store
        latest = read(self.public / "state.json")
        # Pending counts by direct query: a newest-200 window hid
        # older pending rows from the status numbers.
        def _pending_count(prefix, statuses):
            marks = ",".join("?" for _ in statuses)
            try:
                return store.db.execute(
                    "SELECT count(*) FROM operational WHERE id LIKE ? "
                    f"AND json_extract(body,'$.status') IN ({marks})",
                    (prefix + "%", *statuses)).fetchone()[0]
            except Exception:
                return None
        return {"format": "eva-daily/1", "instance": self.instance, "pid": os.getpid(), "at": now(),
                "stage": stage, "identity": store.identity()["id"], "generation": store.genome()["generation"],
                "skills": len(store.genome()["inherited_skill_ids"]),
                "skills_practical": self._practical_counts(store),
                "skills_certification": self._certification_counts(store),
                "activity": store.get("operational", "activity_dispatch", {}).get("decision"),
                "backup": self.backup_status,
                "backup_at": getattr(self, "backup_at", None),
                "backup_failures": getattr(self, "backup_failures", 0),
                "backup_error": getattr(self, "backup_error", None),
                "loop_errors": dict(getattr(self, "loop_errors", {})),
                "selfcheck": getattr(self, "selfcheck_state", None),
                "human_learning": _human_learning_counts(store),
                "recovery_notice": (getattr(store, "recovery_notice", None)
                                    or store.get("operational", "recovery-notice")),
                "voice_last": store.get("operational", "voice-last"),
                "speech_notice": store.get(
                    "operational", "speech-notice"),
                "evaluation": {"inbox_enabled": self.inbox is not None,
                    "ingress": store.get("operational", "daily-evaluation-ingress", {}),
                    "exposure": store.get("operational",
                                          "daily-evaluation-exposure", {})},
                "self_rewrite_pending": _pending_count(
                    "self_rewrite_proposal:",
                    ("proposed", "pending_external_review",
                     "ready_to_adopt")),
                "pc_approvals_pending": _pending_count(
                    "pc_operation_pending_approval:", ("pending",)),
                "session_sweep": getattr(
                    app, "_session_sweep_counts", None),
                "backlog_backpressure": getattr(
                    app, "_backlog_backpressure", None),
                "ready_budget": getattr(app, "_ready_budget", None),
                "fault_sweep": getattr(app, "_fault_sweep_counts", None),
                "goal_sweep": getattr(
                    getattr(app, "workspace", None),
                    "_goal_sweep_counts", None),
                "backends": (app.registry.connection_status()
                             if getattr(app, "registry", None) is not None else
                             [{"kind": row["kind"], "status": row.get("status")}
                              for _, row in store.rows("intelligence_backends")
                              if row.get("enabled")]),
                "public": {"enabled": bool(self.epoch), "status": latest.get("status") if self.epoch else "disabled",
                           "error": latest.get("error") if self.epoch else None,
                           "intents": len(read(self.public / public_intent.QUEUE_FILE).get("intents", []))
                           if self.epoch else 0,
                           "intent_registry": getattr(
                               self, "_intent_sweep_counts", None),
                           "providers": {name: {k: v for k, v in read(provider_state(self.public, name)).items()
                                               if k in {"status", "error", "next", "empty_streak"}}
                                         for name in self.public_providers} if self.epoch else {},
                           "reranker": self._reranker_status(),
                           "reranker_review": reranker_review.status(store)}}

    def _reranker_status(self):
        """Worst lane-reported judging state, else local config.

        The lane processes do the judging; their state files carry
        the last summary.  Before any lane step, the main process's
        own configuration view (env paths set or not) is the honest
        answer.
        """
        worst = None
        for name in self.public_providers:
            state = read(provider_state(self.public, name)).get(
                "reranker")
            if isinstance(state, dict) and state.get("state") in {
                    "unavailable", "unconfigured"}:
                worst = state
                break
            if isinstance(state, dict) and state.get("state") == "ready":
                worst = worst or state
        return worst or reranker.status()

    def backup_allowed(self, app):
        # The storage budget is a growth target, not a reason to stop
        # backing up forever once the DB passes it. The hard gate is
        # physical: enough free disk for the copy plus a reserve.
        estimated = app.store.size()
        return app.resources.telemetry["disk_free_gib"] * 1024**3 > estimated + .15 * 1024**3

    def monitor(self, app):
        try:
            self._monitor(app)
        except Exception as exc:
            self.loop_errors["monitor"] = f"{type(exc).__name__}: {exc}"[:300]

    def _monitor(self, app):
        store = app.store
        def size(path):
            try:
                return path.stat().st_size
            except OSError:
                return None
        def recent_count(table):
            return store.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0]
        from .intelligence.daily_models import KEY
        backend_id = KEY if store.get("operational","inference",{}).get("multi") else LAMQ
        trace = [row["phases"]["response"].get("elapsed_ms") for _, row in store.rows("dialogue_traces", 10)]
        record = {"at": now(), "instance": self.instance, "identity": store.identity()["id"],
                  "db_bytes": size(store.path), "wal_bytes": size(Path(str(store.path) + "-wal")),
                  "backup_bytes": size(store.backup_path), "backup_state": self.backup_status,
                  "log_bytes": size(self.directory / "eva.log"), "worker_log_bytes": size(self.public / "worker.log"),
                  "rss_bytes": psutil.Process().memory_info().rss, "source_limit_mib": app.resources.budget().storage_limit_mib,
                  "derived_index_bytes": getattr(store, "daily_index_bytes", None),
                  "derived_index_limit": getattr(store, "daily_memory_budget", None),
                  "episodes": recent_count("episodes"), "skills": len(store.genome()["inherited_skill_ids"]),
                  "learning_proofs": recent_count("learning_results"), "recent_dialogue_ms": trace,
                  "backend_health": store.get("operational", "daily-backend-health:" + backend_id, {}),
                  "public_health": {k: v for k,v in read(self.public / "state.json").items()
                                    if k in {"status", "empty_streak", "failures", "error", "next"}}}
        log = self.directory / "daily-health.jsonl"
        if (size(log) or 0) > 1_000_000:
            log.replace(log.with_suffix(".previous"))
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    def backup(self, app, *, max_age_seconds=None):
        # Shutdown passes a freshness window: the periodic backup runs
        # every five minutes, so re-copying the whole database (plus
        # verifying it and copying the previous generation) at exit
        # usually repeats work finished minutes ago while the owner
        # waits at the window.  The state itself is already in the
        # checkpointed WAL database; the backup is a recovery copy.
        if (max_age_seconds is not None
                and getattr(self, "backup_status", None) == "saved"
                and getattr(self, "backup_at", None)
                and elapsed(self.backup_at) < max_age_seconds):
            return False
        if not self.backup_allowed(app):
            self.backup_status = "budget_wait"
            self.backup_failures += 1
            self.backup_error = "disk_free_insufficient_for_backup"
            return
        try:
            app.store.checkpoint()
            app.store.backup()
            self.backup_status = "saved"
            self.backup_at = now()
            self.backup_failures = 0
            self.backup_error = None
        except Exception as exc:  # backup failure must never kill the loop
            self.backup_status = type(exc).__name__
            self.backup_failures += 1
            self.backup_error = f"{type(exc).__name__}: {exc}"[:300]

    def ingest(self, app, state):
        if self._generation_gate(app)["gated"]:
            # No receipt is written, so every batch stays
            # ingestible once the backlog drains; the publish
            # gate above stops the lane producing more meanwhile.
            return
        batches = state.get("batches", []) if isinstance(state, dict) else []
        for group in (batches[-32:] if isinstance(batches, list) else []):
            try:
                self._ingest_batch(app, group)
            except Exception as exc:
                # One bad batch must not stall the rest; it stays
                # unreceipted, so a transient failure can retry.
                errors = getattr(self, "loop_errors", None)
                if isinstance(errors, dict):
                    errors["ingest_batch"] = \
                        f"{type(exc).__name__}: {exc}"[:300]

    def _ingest_batch(self, app, group):
        store = app.store
        if not isinstance(group, dict) or group.get("epoch") != self.epoch or not self.epoch:
            return
        body = {key: val for key, val in group.items() if key != "id"}
        if digest(body) != group.get("id"):
            return
        receipt = "daily-research:" + group["id"]
        if store.get("operational", receipt):
            return
        # Intent identity first: whether a row may tie to the intent
        # depends on it, and on the row's reranker verdict.
        intent_id = group.get("intent_id")
        intent_question = group.get("intent_question")
        intent = intent_id if isinstance(intent_id, str) \
            and re.fullmatch(r"[0-9a-f]{64}", intent_id) \
            and group.get("intent_origin") in public_intent.PUBLIC_ORIGINS \
            and isinstance(intent_question, str) \
            and 0 < len(intent_question) <= 400 else None

        def text_field(name):
            value = group.get(name)
            return value if isinstance(value, str) else ""

        sources, claims, valid_rows = [], [], []
        boundary_rows, detached = [], []
        with store.local_experience(), store.transaction():
            for row in (group.get("sources") if isinstance(group.get("sources"), list) else [])[:5]:
                if not isinstance(row, dict):
                    continue
                title, abstract = row.get("title"), row.get("body")
                provider = row.get("provider")
                item = row.get("doi") if provider == "Crossref" else row.get("reference")
                url = source_url(provider, item)
                if (provider not in self.public_providers or not url or not isinstance(title, str)
                        or not 0 < len(title) <= 250 or not isinstance(abstract, str)
                        or not 0 < len(abstract) <= 4600 or not isinstance(row.get("retrieved_at"), str)
                        or row.get("coverage") not in {"abstract", "metadata", "extract"}
                        or row.get("url") != url):
                    continue
                verdict = reranker.verdict_of(row)
                if verdict is None and intent:
                    # An intent batch without verdicts (pre-reranker
                    # batch, hand-edited file) is unavailable, never
                    # a pass: accumulation continues, filling does not.
                    verdict = {"band": reranker.UNAVAILABLE,
                               "score": None, "reason": "unjudged_batch"}
                    row = {**row, "reranker": verdict}
                band = verdict["band"] if verdict else None
                valid_rows.append(row)
                key = digest([row["url"], abstract])
                existing = store.get("research_sources", key)
                # Claims and the tied event are for relevant rows,
                # unjudged association/bootstrap rows, and
                # unavailable association rows: judging being down
                # holds intent filling, but intent-free association
                # discovery continues as before.  Boundary and
                # unrelated rows, and unavailable intent rows,
                # accumulate detached: stored and searchable, tied
                # to no intent, seeding no association, filling
                # nothing.
                tied = band == reranker.RELEVANT or band is None or (
                    band == reranker.UNAVAILABLE and not intent)
                if not existing:
                    provenance = {"source_id": key, "url": row["url"], "provider": provider,
                                  "retrieved_at": row["retrieved_at"], "scope": row["coverage"]}
                    citations = []
                    if tied and row["coverage"] in {"abstract", "extract"}:
                        passages = [s.strip() for s in SENTENCE.split(abstract) if 20 <= len(s.strip()) <= 420]
                        if not passages:
                            passages = [abstract[:400]]
                        for passage in passages[:2]:
                            citations.append(app.research.knowledge.claim(
                                title[:100], "資料の記述", passage, kind="inference", confidence=.42,
                                provenance=provenance, evidence=passage, scope=provider + "の引用", compare=False))
                    store.put("research_sources", key, {**row, **provenance, "claim_ids": citations,
                                                       "query": group.get("query") if isinstance(group.get("query"), str) else "", "daily_public": True,
                                                       "public_material": material_id(row),
                                                       **({"intent_id": intent} if intent and tied else {}),
                                                       "reranker_band": band,
                                                       "near_miss_limit": reranker.NEAR_MISS_NOTE})
                    store.episode("research_source", title + "\n" + abstract[:2800], provenance, key=key)
                    if tied:
                        sources.append(key)
                        claims.extend(citations)
                    else:
                        detached.append(key)
                if intent and band == reranker.BOUNDARY:
                    boundary_rows.append((key, row))
            # Boundary rows wait for EVA's verdict (bounded queue,
            # expiry, lower dispatch priority); overflow is recorded
            # and visible, and fills nothing either way.
            queued, overflow = ([], [])
            if intent and boundary_rows:
                queued, overflow = reranker_review.queue(
                    store, intent_id=intent,
                    intent_origin=group["intent_origin"],
                    question=intent_question,
                    target=text_field("intent_target"),
                    gap=text_field("intent_gap"),
                    goal=text_field("intent_goal"),
                    query=text_field("query"),
                    rows=boundary_rows)
            if sources:
                raw_query = group.get("query")
                query = raw_query.strip() if isinstance(raw_query, str) else ""
                question = intent_question if intent else (
                    f"{query} の資料どうしは、条件や結論がどこで一致するか？" if query else
                    "取得した公開資料には、どんな共通点や未確認の条件があるか？")
                content = {"question": question,
                    "source_ids": sources, "claim_ids": claims,
                    "public_search_witness": {"scope": group.get("question_scope"),
                                              "evidence": group.get("query_evidence", [])},
                    "reranker": {"counts": reranker.band_counts(valid_rows),
                                 "scores": [(reranker.verdict_of(row) or {}).get("score")
                                            for row in valid_rows],
                                 "near_miss_limit": reranker.NEAR_MISS_NOTE}}
                if intent:
                    content.update(
                        intent_id=intent,
                        intent_origin=group["intent_origin"],
                        intent_goal=text_field("intent_goal"),
                        intent_target=text_field("intent_target"),
                        intent_gap=text_field("intent_gap"))
                store.emit(CognitiveEvent("research", "research_followup", content,
                    related_memory_ids=sources,
                    provenance={"provider": store.get("research_sources", sources[0])["provider"],
                                "public_batch": group["id"],
                                **({"intent_id": intent} if intent else {})}))
            # Receipt always, or this batch is rescanned every cycle.
            store.put("operational", receipt,
                      {"sources": sources, "detached_sources": detached,
                       "boundary_queued": queued,
                       "boundary_overflow": overflow,
                       "reranker_counts": reranker.band_counts(valid_rows),
                       "at": now()})
            if intent and reranker.filled(valid_rows):
                # The identical filled condition the lane applied:
                # at least one relevant row (new, or already held
                # from another provider).  Boundary holds for EVA,
                # unrelated/unavailable leave the intent queued for
                # the next reformulation or another provider.
                key = "public-intent:" + intent
                record = store.get("operational", key, {})
                if record.get("state") != "filled":
                    store.put("operational", key, {
                        **record, "kind": "public_intent",
                        "state": "filled", "at": now(),
                        "filled_by": "reranker_relevant",
                        "reranker_scores": [
                            (reranker.verdict_of(row) or {}).get("score")
                            for row in valid_rows],
                        "near_miss_limit": reranker.NEAR_MISS_NOTE})
            elif intent and valid_rows and all(
                    (reranker.verdict_of(row) or {}).get("band")
                    == reranker.UNAVAILABLE for row in valid_rows):
                # Judging unavailable: record why filling is held on
                # the intent itself, so the stall is readable where
                # the intent lives, not only in lane state.
                key = "public-intent:" + intent
                record = store.get("operational", key, {})
                if record and record.get("state") == "queued":
                    store.put("operational", key, {
                        **record, "reranker_unavailable": {
                            "reason": (reranker.verdict_of(valid_rows[0])
                                       or {}).get("reason"),
                            "at": now()}})
        if sources:
            app.activity_sleep.set()

    async def _warm_forecast(self, app):
        """Prefetch the JMA area table once, only while public lookup is
        permitted, so the first weather question is not cold. Failure is
        recorded, never fatal; the dialogue path retries on demand."""
        def permitted():
            return bool(self.web_frontend and self.protected_training is None
                        and not app.closed
                        and app.store.get("permissions", "web", {}).get("enabled") is True)
        try:
            await asyncio.wait_for(self.dialogue_forecast.warm(permitted), timeout=30)
            self.loop_errors.pop("forecast_warm", None)
        except Exception as exc:
            self._forecast_warmed = False
            self.loop_errors["forecast_warm"] = f"{type(exc).__name__}: {exc}"[:300]

    async def selfcheck(self, app):
        """Ask the four real-machine questions once per start and
        record the outcome in selfcheck.json (see eva.selfcheck).
        A failure here is recorded, never fatal to the daily loop."""
        from . import selfcheck
        try:
            await selfcheck.run_once(app)
            self.loop_errors.pop("selfcheck", None)
        except Exception as exc:
            self.loop_errors["selfcheck"] = \
                f"{type(exc).__name__}: {exc}"[:300]

    @staticmethod
    def _certification_counts(store):
        try:
            from .learning.certification import certification_counts
            return certification_counts(store)
        except Exception:
            return None

    @staticmethod
    def _practical_counts(store):
        try:
            from .learning.practical_verification import practical_counts
            return practical_counts(store)
        except Exception:
            return None

    async def practical_verification(self, app):
        """Confirm adopted skills on real data, immediately and then
        as new ones arrive.

        Adoption proof (unseen symbol test) is unchanged; this is the
        second gate.  Skills adopted before the gate existed have no
        record, which reads as unverified, so the first sweep after a
        start confirms all of them at once.  Skills judged under an
        older judge version are rechecked in stage order (past
        missed judgements included); a miss returns to the learning
        candidates inside verify_unverified, and candidates created
        by a misjudgement that no longer stands are marked
        誤判定により無効 there.  Failure here is recorded, never
        fatal to the daily loop.
        """
        while not app.closed:
            # Each phase is isolated: a failure in practical
            # verification must not skip re-measurement or
            # certification (and vice versa).  Errors are recorded
            # per phase and the loop continues to the next sweep.
            checked = {}
            judged = {}
            try:
                from .learning.practical_verification import (
                    verify_unverified)
                checked = verify_unverified(app.store)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.loop_errors["practical_verification"] = (
                    f"{type(exc).__name__}: {exc}"[:300])
            else:
                self.loop_errors.pop("practical_verification", None)
            # Re-measure skills left undetermined only because
            # their contribution record predates the
            # reproducibility ruler, replaying the recorded
            # acquisition.  Under the learning lock so the
            # replay never contends with a live acquisition;
            # waiting for the gap between learning sessions
            # rather than skipping on a busy lock.
            owner = getattr(app, "experience_learning", None)
            if owner is not None:
                try:
                    await asyncio.wait_for(
                        owner.lock.acquire(), timeout=240)
                except (asyncio.TimeoutError, TimeoutError):
                    pass
                except asyncio.CancelledError:
                    raise
                except Exception as exc:
                    self.loop_errors["remeasure_undetermined"] = (
                        f"{type(exc).__name__}: {exc}"[:300])
                else:
                    try:
                        from .learning.daily_growth import (
                            remeasure_undetermined)
                        await remeasure_undetermined(owner)
                    except asyncio.CancelledError:
                        raise
                    except Exception as exc:
                        self.loop_errors[
                            "remeasure_undetermined"] = (
                            f"{type(exc).__name__}: {exc}"[:300])
                    else:
                        self.loop_errors.pop(
                            "remeasure_undetermined", None)
                    finally:
                        owner.lock.release()
            # Certification re-audit: provisional skills are
            # judged on the six gates; only a certified
            # capability raises the generation and counts as
            # a part.  Undetermined (evidence missing) stays
            # open for the next sweep.
            try:
                from .learning.certification import certify_sweep
                judged = certify_sweep(app.store)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.loop_errors["certification"] = (
                    f"{type(exc).__name__}: {exc}"[:300])
            else:
                self.loop_errors.pop("certification", None)
            # Self-rewrite proposals must actually be judged in
            # normal operation, not stay 'proposed' forever.
            try:
                from .self_rewrite import evaluate_pending
                evaluate_pending(app.store)
            except Exception:
                pass
            # Growth hypotheses must actually be trialled and their
            # outcome read back, not stay archived forever.
            try:
                from .cognition.design_findings import verify_pending
                verify_pending(app.store)
            except Exception:
                pass
            certified = [skill_id for skill_id, record
                         in judged.items()
                         if isinstance(record, dict)
                         and record.get("status") == "certified"]
            if certified:
                app.store.episode(
                    "observation",
                    "能力として認定しました: "
                    + "、".join(certified),
                    {"origin": "certification"})
            if checked:
                app.store.episode(
                    "observation",
                    "実資料確認を行いました: " + "、".join(
                        f"{record.get('status')} "
                        f"{record.get('passed')}"
                        f"/{record.get('cases')}"
                        for record in checked.values()
                        if isinstance(record, dict)),
                    {"origin": "practical_verification"})
            await asyncio.sleep(600)

    async def run(self, app):
        self.epoch = None
        try:
            publish(self.public / "permission.json", {"epoch": None})
        except Exception as exc:
            self.loop_errors["permission_publish"] = f"{type(exc).__name__}: {exc}"[:300]
        clock = asyncio.get_running_loop().time
        failures = 0
        while not app.closed:
            try:
                enabled = (app.settings["background_enabled"]
                           and app.store.get("permissions", "web", {}).get("enabled") is True)
                self.permit(enabled)
                if enabled and not self._forecast_warmed and self.web_frontend \
                        and self.protected_training is None:
                    self._forecast_warmed = True
                    asyncio.create_task(self._warm_forecast(app))
                if enabled:
                    if (self.worker is None or self.worker.poll() is not None) and clock() >= self.restart_after:
                        self.restart_after = clock() + 30
                        log_path = self.public / "worker.log"
                        if log_path.exists() and log_path.stat().st_size > 1_500_000:
                            log_path.replace(log_path.with_suffix(".previous"))
                        with log_path.open("ab") as log:
                            # The learning/public-lane Web search uses
                            # its own dedicated Edge profile, sibling
                            # to the conversation profile, opened
                            # visible and minimized immediately like
                            # every EVA search (owner, 2026-12-27).
                            # Separate directories keep the two
                            # processes from locking each other's
                            # profile; neither is the owner's
                            # everyday browser.
                            scratch = getattr(app, "scratch", None)
                            edge_profile = (str(Path(scratch)
                                                / "eva-edge-profile-learning")
                                            if scratch else "")
                            self.worker = subprocess.Popen([sys.executable, "-B", "-m", "eva.research.public_lane",
                                str(self.public), str(os.getpid()), str(psutil.Process().create_time()),
                                self.web_frontend or "", edge_profile],
                                stdin=subprocess.DEVNULL, stdout=log, stderr=log,
                                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0)
                    if app.resources.storage_available():
                        try:
                            with _section(app, "公開検索の意図"):
                                self.publish_public_intents(app)
                        except Exception as exc:
                            self.loop_errors["publish_intents"] = \
                                f"{type(exc).__name__}: {exc}"[:300]
                        for name in self.public_providers:
                            try:
                                with _section(app, "公開資料の取り込み"):
                                    self.ingest(app, read(provider_state(self.public, name)))
                            except Exception as exc:
                                # One provider's bad batch must not stall
                                # the others or freeze daily-status.
                                self.loop_errors[f"ingest:{name}"] = f"{type(exc).__name__}: {exc}"[:300]
                publish(self.directory / "daily-status.json", self.status(app, "running"))
                # Bounds last-alive for post-hoc exit classification
                # (throttled inside; never raises).
                self.lifecycle.heartbeat()
                failures = 0
                self.loop_errors.pop("run", None)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                failures += 1
                self.loop_errors["run"] = f"{type(exc).__name__}: {exc}"[:300]
                try:
                    publish(self.directory / "daily-status.json", self.status(app, "running"))
                except Exception:
                    pass
            await asyncio.sleep(2 if failures == 0 else min(30, 2 * failures))

    async def material_inbox(self, app):
        from .cognition.independent_material import REQUEST, hold_expired, refresh, rejudge_held, visible_examples
        while not app.closed:
            cycle_ok = True
            # Waiting past the limit becomes held, never an unbounded wait;
            # the request stays pending so late supply can still revive it.
            try:
                # Acceptance widens over time; held requests are
                # re-judged each cycle, not only on identical re-proposal.
                rejudge_held(app.store)
                hold_expired(app)
            except Exception as exc:
                cycle_ok = False
                app.store.put("operational", "daily-evaluation-ingress",
                              {"at": now(), "status": "unavailable",
                               "reason": type(exc).__name__})
            if self.inbox is not None:
                try:
                    await self.inbox.poll(app, self.directory / "evaluation-material")
                    refresh(app)
                except Exception as exc:  # never let the inbox loop die silently
                    cycle_ok = False
                    app.store.put("operational", "daily-evaluation-ingress",
                                  {"at": now(), "status": "unavailable", "reason": type(exc).__name__})
            from .cognition.independent_material import request_page
            requests = None
            try:
                requests, self.request_cursor = request_page(app.store, REQUEST, getattr(self,"request_cursor",""))
                self.loop_errors.pop("request_page", None)
            except Exception as exc:
                # Keep the previous evaluation-requests.json: publishing
                # an empty set would look like the requests vanished.
                cycle_ok = False
                self.loop_errors["request_page"] = f"{type(exc).__name__}: {exc}"[:300]
            requests_ok = requests is not None
            if requests is None:
                requests = []
            if self.protected_training is not None:
                try:
                    await self.protected_training.poll(app, self.directory / "evaluation-nominations")
                except Exception as exc:  # record and keep cycling
                    cycle_ok = False
                    app.store.put("operational", "daily-evaluation-ingress",
                                  {"at": now(), "status": "unavailable", "reason": type(exc).__name__})
            if self.inbox is not None or self.protected_training is not None:
                exposure = None
                pending = [row for row in requests
                           if row.get("status")
                           == "pending_independent_material"]
                exposure_reason = ("wire_unavailable" if pending
                                   else "no_pending_requests")
                if self.wire is not None and requests:
                    try:
                        with _section(app, "評価資料の露出確認"):
                            seen = visible_examples(app.store)
                        exposure = self.wire.typed_snapshot(requests, seen)
                        exposure_reason = self.wire.status_reason(requests, seen)
                    except (ValueError, sqlite3.Error) as exc:
                        # Surface the reason code itself (it names the
                        # blocking document for an incomplete exposure
                        # inventory); only code-shaped messages pass, so
                        # no document content can leak into the reason.
                        code = str(exc)
                        exposure_reason = code if re.fullmatch(
                            r"[a-z0-9_:=./-]{1,160}", code) \
                            else type(exc).__name__
                # Record the current state every cycle, available or
                # not.  Writing only failures left a stale
                # "unavailable" record (including the legacy
                # evaluation_exposure_incomplete ingress record from
                # before exposure got its own key) on screen forever
                # after supply had already recovered.
                if exposure is not None:
                    app.store.put("operational", "daily-evaluation-exposure",
                                  {"at": now(), "status": "available",
                                   "reason": None,
                                   "pending": len(pending)})
                elif pending:
                    app.store.put("operational", "daily-evaluation-exposure",
                                  {"at": now(), "status": "unavailable",
                                   "reason": "evaluation_exposure_incomplete:"
                                             + str(exposure_reason),
                                   "pending": len(pending)})
                else:
                    app.store.put("operational", "daily-evaluation-exposure",
                                  {"at": now(), "status": "available",
                                   "reason": None, "pending": 0})
                if cycle_ok:
                    ingress = app.store.get(
                        "operational", "daily-evaluation-ingress", {})
                    if isinstance(ingress, dict) \
                            and ingress.get("status") == "unavailable":
                        # A full clean cycle supersedes the previous
                        # cycle's failure record; per-file rejections
                        # (rejected_or_unavailable) are cleared by the
                        # inbox itself once no file is failing.
                        app.store.put(
                            "operational", "daily-evaluation-ingress",
                            {"at": now(), "status": "available",
                             "reason": None})
                if requests_ok:
                    try:
                        publish(self.directory / "evaluation-exposure.json",
                                exposure or {"status": "incomplete",
                                             "reason": exposure_reason})
                        self.loop_errors.pop("exposure_publish", None)
                    except Exception as exc:
                        self.loop_errors["exposure_publish"] = f"{type(exc).__name__}: {exc}"[:300]
            # Always publish, including the empty set: a stale file with
            # old requests would keep the supply resident working on
            # requests EVA no longer holds.  The one exception is a
            # request_page failure above, where the empty set is not
            # evidence that the requests are gone.
            if requests_ok:
                try:
                    publish(self.directory / "evaluation-requests.json", {"format": "eva-evaluation-requests/1",
                        "requests": requests})
                    self.loop_errors.pop("requests_publish", None)
                except Exception as exc:
                    self.loop_errors["requests_publish"] = f"{type(exc).__name__}: {exc}"[:300]
            await asyncio.sleep(10)

    async def close(self, app):
        # Shutdown must be best-effort per step: one failing step (wire,
        # worker) must not skip the stopped status, and must not
        # propagate into the app's close sequence.  No backup here:
        # EVA.close() takes exactly one final backup after this returns
        # (after its checkpoint, so it captures shutdown writes too).
        # Backing up in both places rotated the generations twice per
        # shutdown and destroyed the previous (.1) copy.
        errors = []
        def guard(label, fn):
            try:
                fn()
            except Exception as exc:
                errors.append(f"{label}:{type(exc).__name__}")
        guard("permit", lambda: self.permit(False))
        if self.wire is not None:
            guard("wire", self.wire.close)
        if self.worker is not None:
            try:
                if self.worker.poll() is None:
                    self.worker.terminate()
                    try:
                        await asyncio.to_thread(self.worker.wait, 5)
                    except subprocess.TimeoutExpired:
                        self.worker.kill()
                        await asyncio.to_thread(self.worker.wait, 5)
            except Exception as exc:
                errors.append(f"worker:{type(exc).__name__}")
        def stopped():
            status = self.status(app, "stopped")
            if errors:
                status["close_errors"] = errors
            publish(self.directory / "daily-status.json", status)
        guard("stopped_status", stopped)
        if errors:
            self.loop_errors["close"] = "; ".join(errors)
