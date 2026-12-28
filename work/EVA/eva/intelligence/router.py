from __future__ import annotations

import asyncio
import itertools
from json import JSONDecodeError
from time import monotonic
from dataclasses import replace

import httpx
from jsonschema import ValidationError

from ..kernel import elapsed, now
from ..resources import GIB
from .backends import (IncompleteGeneration, InferenceBackend, InferenceRequest, InferenceUnavailable,
                       PromptBudgetExceeded, parse_endpoint, structured)
from ..observation_feed import publish, retire, watching
from ..preview_model_transport import BACKEND as PREVIEW_BACKEND, MODEL as PREVIEW_MODEL

FALLBACK_ERRORS = (httpx.HTTPError, ValueError, TypeError, KeyError, ValidationError, TimeoutError, InferenceUnavailable)

# Transport circuit breaker (2026-12-28): consecutive network
# failures (ReadError et al., ~12 inference_unavailable/hour with
# the same-endpoint retry multiplying them) pause BACKGROUND
# inference briefly instead of letting every lane rediscover the
# dead endpoint at full prompt cost.  Dialogue (priority<=2) is
# never blocked; a dialogue success also closes the breaker.
TRANSPORT_BREAKER_THRESHOLD = 3
TRANSPORT_BREAKER_OPEN_SECONDS = 60.0


def _local_destination(backend, model):
    # A stored locality flag is not permission to send to the live HTTP client.
    if not isinstance(backend, InferenceBackend) or model.get("local") is not True:
        return False
    try:
        client = backend.http
        return (backend.local is True and parse_endpoint(str(client.base_url))
                and client.follow_redirects is False and client.trust_env is False)
    except (AttributeError, TypeError, ValueError):
        return False


class Router:
    def __init__(self, store, registry, resources):
        self.store, self.registry, self.resources = store, registry, resources
        self.queue = asyncio.PriorityQueue(maxsize=72)
        self.order = itertools.count()
        self.jobs = {}
        self.running_requests = {}
        self.preempted = set()
        self.closing = False
        self.service = None
        self.enqueued = {}
        self.observer_active = {}
        self.protected = {}
        self.busy_endpoints = {}
        self.foreground_endpoint_priority = False
        # Interactive (dialogue) requests currently submitted or
        # running.  While any exist, background learning inference
        # does not start, and running background inference is
        # preempted (requeued, not lost) so dialogue goes first.
        self.interactive_active = 0
        # Bounded wait for a reconnecting local model on interactive
        # requests; background work never waits here (discovery
        # retries and cognition resumes when the route appears).
        self.model_wait_seconds = 6.
        self._transport_streak = 0
        self._transport_open_until = 0.0

    def _policy(self, request):
        settings=self.store.get("operational","inference",{})
        routes=settings.get("routes",{})
        selected=request.model_preference or routes.get(request.task_type)
        if settings.get("multi") in ("A","B") and request.task_type in ("chat","think","research","extract"):
            selected=routes[request.task_type]
        # Modes B/C prefer Glimmer but must not stall when it is
        # swapped out of VRAM; their Qwen fallback applies even to
        # preference requests.  Other preferences stay pinned.
        fallbacks=settings.get("fallbacks") or {}
        fallback=(fallbacks.get(request.task_type)
                  if isinstance(fallbacks, dict) else None) \
            or settings.get("fallback") or None
        if request.model_preference and settings.get("multi") not in ("B", "C"):
            fallback=None
        # An invalid toggle must not silently enable Auto.
        auto=settings.get("auto",True) is True
        if not auto and not selected and request.task_type in {"chat","think","extract","research"}:
            text_routes={routes.get(task) for task in ("chat","think","extract","research")}-{None,""}
            if len(text_routes)==1:
                selected=text_routes.pop()
        return settings, selected, fallback, auto

    def delegation_allowed(self, request):
        _, selected, _, auto=self._policy(request)
        return not request.local_only and auto and not selected

    def ranked(self, request, *, capability=None):
        settings, selected, fallback, auto=self._policy(request)
        def resolve(reference, rows):
            if not reference:
                return None
            exact = next((key for key, _ in rows if key == reference), None)
            if exact is not None:
                return exact
            matches = [key for key, model in rows if model.get("model_id") == reference]
            return matches[0] if len(matches) == 1 else None
        rows = self.store.rows("model_registry", 400)
        primary_key, fallback_key = resolve(selected,rows), resolve(fallback,rows)
        pinned = bool(selected) or not auto
        priorities = {key: priority for key, priority in ((fallback_key,1),(primary_key,2)) if key is not None}
        dynamic = settings.get("multi")=="D" and not selected and request.task_type in ("think","chat","research","extract")
        if dynamic:
            priorities=dict.fromkeys(settings["limits"],1)
            last=self.store.get("operational","daily-last-model",{}).get("key")
        preferred = settings.get("backend_priority", "llama.cpp")
        capability = capability or ("image" if request.modality == "image" else "chat")
        available = self.resources.vram_available_gib()
        pressure = self.resources.pressure(self.resources.budget())
        options = []
        for key, model in rows:
            if (not model.get("availability") or not model.get("capabilities", {}).get(capability)
                    or model["backend_id"] not in self.registry.backends):
                continue
            if request.local_only and not _local_destination(
                    self.registry.backends.get(model["backend_id"]), model):
                continue
            if (settings.get("multi") in ("A","B") and capability=="chat"
                    and key not in (settings["routes"]["chat"], fallback_key)):
                # Single-model modes stay pinned to their route, except
                # the configured fallback (mode B -> Qwen when Glimmer
                # is not answering).
                continue
            if settings.get("multi") and capability=="chat" and key not in settings["limits"]:
                continue
            if pinned and key not in priorities:
                continue
            bench = self.store.get("model_benchmarks", key, {})
            quality = bench.get("task_quality_scores", {}).get(request.task_type, .45)
            speed = min(1, bench.get("generation_speed", 0) / 80)
            latency = min(1, bench.get("first_token_latency", 0) / 8)
            size = model.get("estimated_memory")
            fit_penalty = .9 if available is not None and size and size / GIB > available and not model.get("loaded") else 0.
            fast = .55 * speed - .26 * latency if request.task_type in {"think", "chat"} else .22 * speed
            structured_bonus = .3 * bench.get("structured_output_success_rate", .4) if request.response_schema else 0.
            recent_failure = model.get("last_failure")
            penalty = .55 if recent_failure and elapsed(recent_failure) < 65 else 0.
            score = (quality + fast + structured_bonus - penalty - fit_penalty * (1 + pressure)
                     + .14 * (model["backend_kind"] == preferred) + .18 * bool(model.get("loaded"))
                     + .27 * (fallback_key == key))
            if dynamic:
                score += .22 * (key==last)
                if request.task_type=="research":
                    score += .12 * quality
            options.append((priorities.get(key,0) if pinned else 0, score, key, model))
        return [(key, model) for _, _, key, model in sorted(options, key=lambda t: (-t[0], -t[1], t[2]))]

    async def _dispatch(self):
        waiting = None
        try:
            while True:
                if len(self.jobs) >= self.resources.budget().inference_workers:
                    await asyncio.wait(tuple(self.jobs.values()), return_when=asyncio.FIRST_COMPLETED, timeout=.3)
                    continue
                # Keep an inference slot available for interaction whenever the configured budget permits it.
                _, _, request, future, handler = await self.queue.get()
                waiting = future
                if future.cancelled():
                    waiting = None
                    continue
                if request.priority > 2 and (self.jobs
                        or getattr(self, "interactive_active", 0)):
                    # Background learning waits while dialogue is
                    # queued or running, and while any job holds a
                    # slot: starting it would only queue it at the
                    # single endpoint ahead of the next dialogue.
                    self.queue.put_nowait((request.priority, next(self.order), request, future, handler))
                    waiting = None
                    await asyncio.sleep(.08)
                    continue
                task = asyncio.create_task(self._complete(future, handler, request), name=f"inference:{request.request_id}")
                self.jobs[request.request_id] = task
                self.running_requests[request.request_id] = request
                self._observe_phase(request,"planning")
                task.add_done_callback(lambda finished, key=request.request_id: self._clear(key, finished))
                waiting = None
        finally:
            if waiting and not waiting.done():
                waiting.cancel()

    def _clear(self, key, finished):
        if self.jobs.get(key) is not finished:
            return
        self.jobs.pop(key, None)
        self.running_requests.pop(key, None)
        self.observer_active.pop(key,None)
        self.preempted.discard(key)

    def _observe_phase(self, request, stage, model=None):
        self.observer_active[request.request_id]={"request_id":request.request_id,"task":request.task_type,
                                                   "stage":stage,"model":model}

    async def _complete(self, future, handler, request):
        try:
            result = await handler(request)
            if not future.done():
                future.set_result(result)
        except asyncio.CancelledError:
            if request.request_id in self.preempted and not self.closing and not future.done():
                publish(self.store,"inference_preempted",request_id=request.request_id,task=request.task_type,reason="interactive_priority")
                self.enqueued[request.request_id]=monotonic()
                try:
                    self.queue.put_nowait((request.priority, next(self.order), request, future, handler))
                except asyncio.QueueFull:
                    exc = InferenceUnavailable("中断した背景推論を再開できません")
                    exc.queue_full = True
                    future.set_exception(exc)
            else:
                future.cancel()
            raise
        except Exception as exc:
            if not future.done():
                future.set_exception(exc)

    async def _submit(self, request, handler):
        if self.closing:
            raise InferenceUnavailable("推論サービスは終了処理中です")
        interactive = request.priority <= 2
        if interactive:
            self.interactive_active = \
                getattr(self, "interactive_active", 0) + 1
        if not interactive and self.queue.qsize() >= 63:
            exc = InferenceUnavailable("背景推論の待機上限に達しました")
            exc.queue_full = True
            raise exc
        if self.service is None or self.service.done():
            self.service = asyncio.create_task(self._dispatch(), name="inference-queue")
        future = asyncio.get_running_loop().create_future()
        try:
            self.queue.put_nowait((request.priority, next(self.order), request, future, handler))
        except asyncio.QueueFull as exc:
            if interactive:
                self.interactive_active -= 1
            full = InferenceUnavailable("推論待機列が満杯です")
            full.queue_full = True
            raise full from exc
        self.enqueued[request.request_id]=monotonic()
        publish(self.store,"inference_queued",request_id=request.request_id,task=request.task_type,
                reason="scheduler",queue_depth=self.queue.qsize())
        if interactive:
            foreground = self._policy(request)[1] if self.foreground_endpoint_priority else None
            for key, running in list(self.running_requests.items()):
                shared = foreground is not None and foreground == self._policy(running)[1]
                if not shared and len(self.jobs) < self.resources.budget().inference_workers:
                    continue
                if running.priority > 2 and key not in self.preempted:
                    # Dialogue first: stop every background learning
                    # inference sharing the endpoint (parallel lanes
                    # can hold several), including one already
                    # generating.  Preempted work is requeued by
                    # _complete, not lost; it resumes after dialogue.
                    self.preempted.add(key)
                    # Yield first so that the task's cancellation handler is installed.
                    asyncio.get_running_loop().call_soon(self.jobs[key].cancel)
        try:
            return await future
        except asyncio.CancelledError:
            self.cancel(request.request_id)
            publish(self.store,"inference_cancelled",request_id=request.request_id,task=request.task_type,
                    reason="caller_cancelled")
            raise
        finally:
            if interactive:
                self.interactive_active = max(
                    0, getattr(self, "interactive_active", 1) - 1)
            self.enqueued.pop(request.request_id,None)
            retire(self.store,request.request_id)

    def cancel(self, request_id):
        task = self.jobs.get(request_id)
        if task:
            task.cancel()
        return task is not None

    async def close(self, *, timeout=8.):
        self.closing = True
        tasks = [task for task in
                 [self.service, *self.jobs.values()] if task is not None]
        for task in tasks:
            task.cancel()
        if tasks:
            # A job ignoring cancellation must not freeze shutdown;
            # queued futures are still released below.
            await asyncio.wait(tasks, timeout=timeout)
        while not self.queue.empty():
            *_, future, _handler = self.queue.get_nowait()
            future.cancel()

    def turn_deadline(self, request, default, *, options=None):
        # The controller's deadline covers all attempts plus bounded queue time.
        # A configured local inference timeout must not be cut short here.
        options = (self.ranked(request) if options is None else options)[:4]
        configured = [getattr(self.registry.backends.get(row.get("backend_id")), "generation_timeout", 0)
                      for option in options if isinstance(option, tuple) for _, row in [option]]
        # A single-server backend may still be completing a background call.
        # Count only the remaining allowance, not its total duration again.
        occupied=max((end-monotonic() for end in self.protected.values()),default=0.)
        queue=min(300.,max(0.,occupied))+8
        if not any(configured):
            return max(default,request.timeout+queue) if occupied>0 else default
        return max(default, sum(n or request.timeout for n in configured) + queue)

    async def _await_route(self, request):
        """Interactive request with no route: trigger an immediate
        reconnect attempt and wait briefly for the model to appear,
        instead of failing at once while discovery is mid-retry."""
        try:
            rows = self.registry.connection_status()
        except Exception:
            rows = []
        if rows and all(row.get("status") == "online" for row in rows):
            return
        if self.ranked(request):
            return
        self.registry.request_refresh()
        deadline = monotonic() + self.model_wait_seconds
        while not self.closing:
            remaining = deadline - monotonic()
            if remaining <= 0:
                return
            await asyncio.sleep(min(0.25, remaining))
            if self.ranked(request):
                return

    def _transport_failure(self):
        streak = getattr(self, "_transport_streak", 0) + 1
        self._transport_streak = streak
        if streak >= TRANSPORT_BREAKER_THRESHOLD:
            self._transport_open_until = (
                monotonic() + TRANSPORT_BREAKER_OPEN_SECONDS)
            publish(self.store, "inference_circuit_open",
                    reason="transport_streak", status="open")
        return streak

    def _transport_success(self):
        self._transport_streak = 0
        self._transport_open_until = 0.0

    def circuit_open_remaining(self):
        return max(0.0, getattr(self, "_transport_open_until", 0.0)
                   - monotonic())

    async def generate(self, request):
        if request.priority > 2:
            remaining = self.circuit_open_remaining()
            if remaining > 0:
                exc = InferenceUnavailable(
                    "背景推論は輸送障害のため短時間停止中です")
                exc.circuit_open = True
                exc.retry_after_s = round(remaining, 1)
                raise exc
        if request.priority <= 2 and not self.closing:
            await self._await_route(request)
        return await self._submit(request, self._generate)

    def _generation_window(self, request, configured):
        # This reads the latest completed resource sample. A queue/endpoint
        # check must not count a second low-memory sample or poll hardware.
        budget=self.resources.budget()
        pressure=self.resources.pressure(budget)
        mode=getattr(self.resources,"mode","AUTO")
        # CPU pressure throttles scheduling; it does not predict memory needed by
        # an already configured provider. The dedicated memory guard still caps it.
        ceiling=(configured if configured and mode=="AUTO" and not self.resources.memory_limited() else
                 min(configured or budget.token_budget,budget.token_budget))
        if request.resource_ceiling:
            ceiling=min(ceiling,request.resource_ceiling[1])
        return budget,pressure,mode,ceiling

    async def _generate(self, request):
        options = self.ranked(request)
        if not options:
            publish(self.store,"inference_finished",request_id=request.request_id,task=request.task_type,
                    status="failed",reason="route_unavailable")
            exc = InferenceUnavailable("指定先が未設定・未接続、またはこの活動に非対応です。知能資源で設定を確認してください。")
            exc.no_viable_route = True
            raise exc
        failures = []
        exhausted = 0
        overfull = 0
        transport_failed = False
        failure_kind = None
        _, primary, _, auto=self._policy(request)
        # One total allowance for the whole request, not one per
        # candidate: with the allowance reset per option, a reset
        # connection (WinError 10054 on the real machine, twice in
        # three minutes) moved to the next candidate and bought
        # another full 240 seconds, so a single cognition turn could
        # run far past the limit the display and the session expect.
        overall_started = monotonic()
        overall_allowance = max(
            getattr(self.registry.backends[model["backend_id"]],
                    "generation_timeout", 0) or request.timeout
            for _key, model in options[:4])
        if request.resource_ceiling:
            overall_allowance = min(overall_allowance,
                                    request.resource_ceiling[2])
        for key, model in options[:4]:
            if monotonic() - overall_started >= overall_allowance:
                break
            backend = self.registry.backends[model["backend_id"]]
            preview = model["backend_id"] == PREVIEW_BACKEND and model["model_id"] == PREVIEW_MODEL
            configured=getattr(backend,"generation_tokens",0)
            daily=self.store.get("operational","inference",{})
            if daily.get("multi") and key in daily["limits"]:
                configured=daily["limits"][key]
                own=(daily.get("contexts") or {}).get(key,daily["context"])
                model={**model,"context_length":min(model.get("context_length") or own,own)}
            budget,pressure,resource_mode,ceiling=self._generation_window(request,configured)
            capacity=ceiling if configured else min(request.token_budget,ceiling)
            adaptive=request.adaptive_budget or configured>2048
            if adaptive and configured:
                # Configured tokens are the ceiling, not the amount reserved
                # for every phase. Preserve distinct request-level budgets.
                capacity=min(capacity,max(request.token_budget,int(request.token_budget*1.6)))
            elif adaptive:
                capacity=min(capacity,request.token_budget)
            context=dict(request.context)
            length=model.get("context_length")
            length=length if type(length) is int and length>0 else None
            if getattr(backend,"kind",None)=="ollama" and (pressure>=.75 or budget.token_budget<600):
                length=min(4096,length) if length else 4096
                context["context_limit"]=length
            elif getattr(backend,"kind",None)=="ollama" and length and request.modality=="text":
                # Ollama's advertised training window need not be allocated by
                # default. Request a bounded runtime window as well as planning it.
                length=min(length,4096)
                context["context_limit"]=length
            if request.resource_ceiling:
                max_context=request.resource_ceiling[0]
                length=min(length,max_context) if length else max_context
            candidate=replace(request,token_budget=capacity,context=context,context_length=length,adaptive_budget=adaptive,
                              diagnostics=request.diagnostics if request.diagnostics is not None else [])
            started=monotonic()
            allowance=getattr(backend,"generation_timeout",0) or candidate.timeout
            if request.resource_ceiling:
                allowance=min(allowance,request.resource_ceiling[2])
            allowance=min(allowance,
                          overall_allowance-(started-overall_started))
            succeeded=False
            endpoint=None
            if model["local"] and getattr(backend,"kind",None)=="compatible":
                from urllib.parse import urlsplit
                parsed=urlsplit(backend.base)
                endpoint=(parsed.scheme,parsed.port or (443 if parsed.scheme=="https" else 80))
            queue_ms=round((monotonic()-self.enqueued.get(request.request_id,monotonic()))*1000)
            queue_ms=max(0,queue_ms)
            # The lock and any retry backoff may outlive the resource sample
            # used at admission. Always tighten *before* packing a wire request,
            # never refill a prior ceiling or restart the original deadline.
            async def dispatch(attempt):
                nonlocal budget,resource_mode,capacity,ceiling,candidate
                begin=monotonic()
                live_configured=getattr(backend,"generation_tokens",0)
                if daily.get("multi") and key in daily["limits"]:
                    live_configured=min(live_configured,configured)
                budget,_,resource_mode,live=self._generation_window(request,live_configured)
                ceiling=min(ceiling,live)
                capacity=min(capacity,ceiling)
                if candidate.token_budget>ceiling:
                    attempt["planned_before_dispatch_tokens"]=candidate.token_budget
                    candidate=replace(candidate,token_budget=ceiling)
                attempt.update(configured_tokens=live_configured or None,
                    resource_mode=resource_mode,resource_tokens=budget.token_budget,
                    resource_configured_tokens=self.resources.configured_budget().token_budget,
                    resource_reasons=self.resources.control()["reasons"],resource_effective_ceiling=ceiling,
                    max_tokens=candidate.token_budget,resource_recheck_us=round((monotonic()-begin)*1e6))
                # The outer total deadline includes queueing at the endpoint, packing and
                # provider I/O. A second asyncio timer here can cancel the HTTP socket's
                # asynchronous cleanup while it is unwinding the original timeout.
                dispatched=replace(candidate,_router_owns_deadline=True)
                return await self._invoke(backend,model,dispatched,attempt)

            previous=None
            for number in range(2):
                remaining=allowance-(monotonic()-started)
                attempt={"model":model["model_id"],"backend":model["backend_kind"],"local":model["local"],
                         "mode":getattr(backend,"schema_format",None) if candidate.response_schema else "text",
                         "reported_structured":bool(model["capabilities"].get("structured")),
                         "reasoning_effort":getattr(backend,"reasoning_effort","") or None,
                         "requested_tokens":request.token_budget,"configured_tokens":configured or None,
                         "resource_tokens":budget.token_budget,"resource_mode":resource_mode,
                         "resource_configured_tokens":self.resources.configured_budget().token_budget,
                         "resource_reasons":self.resources.control()["reasons"],
                         "resource_effective_ceiling":ceiling,
                         "max_tokens":candidate.token_budget,"timeout_s":remaining,"status":"submitted",
                         "retry_index":number,"queue_ms":queue_ms,
                         "policy":"dynamic" if daily.get("multi")=="D" and not primary else "fixed" if primary or not auto else "auto",
                         "explicit_fallback_used":bool(primary and primary not in (key,model["model_id"]))}
                if previous:
                    attempt["previous_attempt"]=previous
                candidate.diagnostics.append(attempt)
                lap=monotonic()
                attempt["_attempt_start"]=lap
                try:
                    if candidate.local_only and candidate.local_source_check is not None:
                        # Heavy authority revalidation runs BEFORE
                        # the endpoint lock is taken (it consumed
                        # ~260s/hour inside the lock, delaying the
                        # generation it guarded and every lane
                        # behind it).  The in-lock call in _invoke
                        # still runs, but the session-side memo
                        # makes it exact-cheap unless the store
                        # changed during the endpoint wait.
                        candidate.local_source_check()
                    if endpoint is not None:
                        # A cancelled client need not mean the server has released its GPU.
                        # Queueing behind another lane at the single
                        # endpoint is not generation: the wait gets its
                        # own bounded window and does not eat this
                        # request's allowance, or lanes expire while
                        # waiting their turn.  The dispatch itself
                        # keeps the original allowance timeout.
                        self._observe_phase(candidate,"endpoint_wait",model["model_id"])
                        lock=self.busy_endpoints.setdefault(endpoint,asyncio.Lock())
                        wait_started=monotonic()
                        async with asyncio.timeout(max(0,remaining)+allowance):
                            await lock.acquire()
                        waited=monotonic()-wait_started
                        attempt["endpoint_wait_ms"]=round(waited*1000)
                        started+=waited
                        overall_started+=waited
                        remaining=allowance-(monotonic()-started)
                        self.protected[request.request_id]=monotonic()+max(0,remaining)
                        try:
                            async with asyncio.timeout(max(0,remaining)):
                                output=await dispatch(attempt)
                        finally:
                            self.protected.pop(request.request_id,None)
                            lock.release()
                    else:
                        async with asyncio.timeout(max(0,remaining)):
                            output=await dispatch(attempt)
                    attempt["status"]="decoded"
                    if daily.get("multi"):
                        self.store.put("operational","daily-last-model",{"key":key})
                    succeeded=True
                    break
                except asyncio.CancelledError:
                    attempt["status"]="cancelled"
                    raise
                except PermissionError:
                    if candidate.local_source_check is not None:
                        attempt.update(status="failed",error="local_source_access")
                    raise
                except FALLBACK_ERRORS as exc:
                    attempt.update(status="failed",error=type(exc).__name__)
                    if isinstance(exc,httpx.HTTPStatusError):
                        attempt["http_status"]=exc.response.status_code
                    if isinstance(exc,ValidationError):
                        # User/model-generated property names are not diagnostic metadata.
                        attempt["schema_depth"]=len(exc.absolute_path)
                        attempt["schema_rule"]=exc.validator
                    if isinstance(exc,(TimeoutError,httpx.TimeoutException)):
                        attempt["timeout_phase"]="provider" if attempt.get("provider_started") else "endpoint_wait"
                    if (number==0 and endpoint is not None
                            and isinstance(exc,httpx.NetworkError)
                            and remaining-(monotonic()-lap)>10):
                        # A reset connection to the local model server
                        # is usually the server dropping one socket,
                        # not the route being gone.  Retry the same
                        # endpoint once, inside the same total
                        # allowance, instead of spending a fresh
                        # allowance on the next candidate.
                        attempt["adjustment"]="retry_same_endpoint_network"
                        self._observe_phase(candidate,"retry_wait",model["model_id"])
                        await asyncio.sleep(1.0)
                        continue
                    if (number==0 and endpoint is not None and attempt.get("http_status")==503
                            and remaining-(monotonic()-lap)>3):
                        attempt["adjustment"]="retry_same_endpoint_busy"
                        self._observe_phase(candidate,"retry_wait",model["model_id"])
                        await asyncio.sleep(min(1.0,remaining/8))
                        continue
                    # An estimate -- calibrated or cold -- is still not
                    # an exact tokenizer, and the cold estimate is the
                    # one most likely to diverge from the measured
                    # count.  On a provider context rejection, retry
                    # once on the same fixed route, guarded by the
                    # measured divergence when the provider reported
                    # prompt tokens, else by the conservative byte
                    # size.  Gating this on calibration alone left a
                    # cold-estimate false "fits" with no recovery.
                    if (number==0 and endpoint is not None and (attempt.get("input_estimate") is not None or attempt.get("lamq_count_state")=="used")
                            and remaining-(monotonic()-lap)>4 and
                            (attempt.get("length_cause")=="context_window" or
                             isinstance(exc,httpx.HTTPStatusError) and exc.response.status_code in (400,413,422)
                             and (not exc.response.is_stream_consumed or any(t in exc.response.text[:1024].casefold()
                                  for t in ("context length","context window","context_length","maximum context"))))):
                        if attempt.get("lamq_count_state")=="used":
                            backend._lamq_count_disabled=True
                        backend.reset_context_estimate(model["model_id"],candidate,model["capabilities"])
                        measured=attempt.get("prompt_tokens")
                        estimate=attempt.get("input_estimate") or 0
                        divergence=(measured-estimate+256
                                    if type(measured) is int and measured>0
                                    else (attempt.get("input_wire_utf8") or 0)-estimate)
                        candidate=replace(candidate,extra_prompt_guard=max(384,candidate.extra_prompt_guard,divergence))
                        attempt["adjustment"]="retry_context_with_conservative_estimate"
                        continue
                    # Reasoning-only truncation (empty content, finish
                    # length) is retried larger even when the caller
                    # opted out of length retries: the answer never
                    # started, so a bigger budget is the whole fix and
                    # falling through to a stopped fallback only
                    # misreports a healthy primary as disconnected.
                    reasoning_only=bool(attempt.get("reasoning_chars")
                                        and not attempt.get("final_chars"))
                    policy_retry=(number==0 and model["local"] and remaining-(monotonic()-lap)>=4
                                  and isinstance(exc,IncompleteGeneration)
                                  and (candidate.retry_length or reasoning_only))
                    if policy_retry and attempt.get("length_cause")=="context_window" and length and (
                            candidate.packet or candidate.optional_context):
                        guard=max(384,attempt["prompt_tokens"]-attempt.get("input_estimate",0)+256)
                        candidate=replace(candidate,extra_prompt_guard=guard)
                        attempt["adjustment"]="repack_context"
                        continue
                    if preview and policy_retry and attempt.get("length_cause")=="generation_budget":
                        prior_wire=attempt.get("wire_max_tokens")
                        left=remaining-(monotonic()-lap)
                        # Share the original deadline, and allocate meaningfully
                        # more completion space only if the packed context permits.
                        if (type(prior_wire) is int and prior_wire>0 and length
                                and left>=max(8.,monotonic()-lap)):
                            next_cap=min(ceiling,length-384,max(capacity,prior_wire*2))
                            if next_cap>=prior_wire+256:
                                packet=candidate.packet
                                if packet:
                                    packet=replace(packet,completion_floor=max(packet.completion_floor,prior_wire+256))
                                measured=attempt.get("prompt_tokens")
                                target=attempt.get("wire_prompt_pack_target")
                                identity=attempt.get("wire_prompt_sha256")
                                receipt=(identity,measured,target,attempt.get("calibration_factor")) if (
                                    attempt.get("http_response_received") is True
                                    and type(measured) is int and 0<measured<length
                                    and type(target) is int and 0<target<=prior_wire and identity) else None
                                candidate=replace(candidate,token_budget=next_cap,packet=packet,
                                                  _prior_wire_completion=prior_wire,
                                                  _preview_retry_measurement=receipt)
                                attempt["adjustment"]="retry_preview_larger_generation"
                                continue
                    if (number==0 and candidate.retry_schema and candidate.response_schema and model["local"] and
                            isinstance(exc,(JSONDecodeError,ValidationError)) and
                            remaining-(monotonic()-lap)>max(5.,monotonic()-lap+3)):
                        candidate=replace(candidate,messages=[*candidate.messages[:-1],
                            {"role":"system","content":"指定されたスキーマに合うJSONオブジェクトだけを返す。"
                             "Markdownの囲み、解説、スキーマにない項目は出力しない。"},candidate.messages[-1]])
                        attempt["adjustment"]="retry_strict_json_same_model"
                        continue
                    if not preview and policy_retry and attempt.get("length_cause")=="generation_budget" and capacity<ceiling and (not adaptive or attempt["max_tokens"]>=capacity):
                        new_cap=min(ceiling,capacity*2,length-384 if length else ceiling)
                        candidate=replace(candidate,token_budget=new_cap)
                        attempt["adjustment"]="raise_completion_within_ceiling"
                        continue
                    # A retry refused before HTTP never replaces the evidence
                    # that received length with a claim about the provider.
                    exhausted+=int(isinstance(exc,IncompleteGeneration))
                    overfull+=int(isinstance(exc,PromptBudgetExceeded))
                    record=self.store.get("model_registry",key,model)
                    if not isinstance(exc,PromptBudgetExceeded):
                        self.store.put("model_registry",key,{**record,"last_failure":now(),
                            "failure_count":record.get("failure_count",0)+1,"last_error":type(exc).__name__})
                    if (getattr(self.registry, "report_local_recovery", False) and model.get("local")
                            and isinstance(exc, (httpx.NetworkError, httpx.ConnectTimeout))):
                        self.registry.transport_lost(model["backend_id"])
                    failures.append(f"{model['display_name']} ({type(exc).__name__})")
                    failure_kind = type(exc).__name__
                    if isinstance(exc, httpx.NetworkError):
                        transport_failed = True
                    break
                finally:
                    if attempt.get("status") == "decoded" or \
                            attempt.get("http_response_received"):
                        self._transport_success()
                    elif attempt.get("error") in {
                            "ReadError", "ConnectError",
                            "ConnectTimeout", "ReadTimeout",
                            "WriteError", "WriteTimeout",
                            "PoolTimeout", "NetworkError",
                            "RemoteProtocolError"}:
                        attempt["transport_streak"] = \
                            self._transport_failure()
                        if self.circuit_open_remaining() > 0:
                            attempt["circuit_open"] = True
                    if attempt.get("error") and not attempt.get("failure_stage"):
                        attempt["failure_stage"]=("endpoint_wait" if not attempt.get("provider_started") else
                            "generation" if attempt.get("error")=="IncompleteGeneration" else
                            "response_validation" if attempt.get("error") in ("ValidationError","JSONDecodeError") else
                            "provider_response" if attempt.get("http_response_received") else "transport_or_preflight")
                    attempt.pop("_attempt_start",None)
                    attempt["ms"]=round((monotonic()-lap)*1000)
                    attempt["budget_adjustment_reasons"]=[code for code,applied in (
                        ("resource_recheck","planned_before_dispatch_tokens" in attempt),
                        ("adaptive_phase_ceiling",adaptive and capacity<ceiling),
                        ("resource_guard",bool(attempt.get("resource_reasons")) and budget.token_budget<(configured or capacity)),
                        ("context_fit",attempt.get("max_tokens",capacity)<capacity or bool(attempt.get("omitted_units"))),
                        ("configured_or_resource_ceiling",capacity<request.token_budget),
                        ("retry_policy",bool(attempt.get("adjustment")))) if applied]+attempt.get("fit_reasons",[])
                    # The latest-attempt row normally replaces the failed one.
                    # Keep a bounded, metadata-only witness for this same route.
                    previous={k:attempt[k] for k in ("retry_index","status","error","http_status","failure_stage",
                        "adjustment","wire_max_tokens","wire_reasoning_effort","schema_rule","schema_depth","ms",
                        "length_cause","prompt_tokens","completion_tokens","finish_reason") if k in attempt}
                    self.store.put("operational","inference_budget:"+request.task_type,dict(attempt))
                    reporter=getattr(self,"_preview_attempt_reporter",None)
                    if preview and request.task_type=="think" and reporter is not None:
                        reporter(dict(attempt))
                    publish(self.store,"inference_finished",request_id=request.request_id,task=request.task_type,
                            reason=attempt.get("error"),**{k:attempt[k] for k in (
                            "model","queue_ms","endpoint_wait_ms","ms","prompt_tokens","completion_tokens",
                            "reasoning_chars","reasoning_tokens","finish_reason","status","http_status","timeout_phase","adjustment",
                            "provider_started","http_request_started","http_response_received","wire_reasoning_effort",
                            "schema_rule","schema_depth","requested_tokens","configured_tokens","resource_configured_tokens","resource_tokens",
                            "resource_effective_ceiling","resource_reasons","max_tokens","effective_completion_tokens",
                            "planned_before_dispatch_tokens","resource_recheck_us",
                            "packing_requested_tokens","wire_max_tokens","reclaimed_completion_tokens","completion_floor_tokens","failure_stage","planned_completion_tokens","input_estimate","input_estimate_before","omitted_units","length_cause","budget_adjustment_reasons","wire_record_ids",
                            "lamq_count_state","lamq_count_tokens","lamq_count_guard_tokens","lamq_usage_delta","lamq_count_match")
                            if k in attempt})
            if not succeeded:
                continue
            if failures or (primary and primary not in (key,model["model_id"])):
                # Operational telemetry is not material for cognition, even on existing DBs.
                self.store.put("operational","inference_fallback:"+request.task_type,{
                    "at":now(),"model":model["model_id"],"failed_attempts":len(failures),
                    "kind":"explicit" if primary else "auto"})
            return output, key
        if failures and overfull==len(failures):
            raise PromptBudgetExceeded("必須入力と生成枠がモデルのコンテキストに収まりません")
        if failures and exhausted==len(failures):
            raise IncompleteGeneration("回答が完成する前に生成トークンの上限に達しました")
        exc = InferenceUnavailable(
            "推論に失敗しました: " + " / ".join(failures))
        if transport_failed:
            # The wire died, not the model: callers that measure
            # the model (baseline re-measurement) may wait for
            # the route instead of counting this as an answer.
            exc.transport_failure = True
        if failure_kind:
            # Why the attempt produced no usable answer (schema
            # validation, empty content, ...), so a measurement
            # record can name it instead of a bare wrapper type.
            exc.failure_kind = failure_kind
        raise exc

    async def _invoke(self, backend, model, candidate, attempt):
        if candidate.local_only and not _local_destination(backend, model):
            if candidate.local_source_check is not None:
                raise PermissionError("保存資料はローカル推論のみで使用できます")
            raise InferenceUnavailable("ローカル推論先を確認できません")
        if candidate.local_source_check is not None:
            if not candidate.local_only:
                raise PermissionError("保存資料はローカル推論のみで使用できます")
            candidate.local_source_check()
        self._observe_phase(candidate,"provider",model["model_id"])
        attempt["provider_started"]=True
        attempt["endpoint_wait_ms"]=max(0,round((monotonic()-attempt.pop("_attempt_start",monotonic()))*1000))
        publish(self.store,"inference_started",request_id=candidate.request_id,task=candidate.task_type,
                model=model["model_id"],queue_ms=attempt["queue_ms"],reason="request_dispatched")
        if not watching(self.store):
            return await backend.generate(model["model_id"],candidate,model["capabilities"])
        def reasoning(text):
            if candidate.local_source_check is not None:
                candidate.local_source_check()
            publish(self.store,"reasoning_delta",request_id=candidate.request_id,task=candidate.task_type,
                    model=model["model_id"],text=text)
        candidate=replace(candidate,reasoning_observer=reasoning)
        if (getattr(backend,"kind",None)=="compatible" and model["local"]
                and model["capabilities"].get("stream") and candidate.modality=="text"
                and callable(getattr(backend,"stream",None))):
            from contextlib import aclosing
            async with aclosing(backend.stream(model["model_id"],candidate,model["capabilities"])) as stream:
                output="".join([chunk async for chunk in stream])
            return structured(output,candidate.response_schema) if candidate.response_schema else output
        return await backend.generate(model["model_id"],candidate,model["capabilities"])

    async def embed(self, texts, *, local_only=True, scope_check=None):
        if scope_check is not None and not local_only:
            raise PermissionError("権限を照合する検索はローカル推論のみです")
        request = InferenceRequest("embed", [], local_only=local_only, priority=12, timeout=25)

        async def run(req):
            for key, model in self.ranked(req, capability="embed")[:3]:
                try:
                    backend = self.registry.backends.get(model["backend_id"])
                    if backend is None or (req.local_only and not _local_destination(backend, model)):
                        continue
                    if scope_check is not None:
                        scope_check()
                    result = await backend.embed(model["model_id"], texts, req.timeout)
                    if scope_check is not None:
                        if not _local_destination(backend, model) or self.registry.backends.get(model["backend_id"]) is not backend:
                            raise PermissionError("ローカル検索先が変更されました")
                        scope_check()
                    if len(result) == len(texts) and result and len({len(row) for row in result}) == 1 and len(result[0]):
                        return f"model:{key}:{len(result[0])}", result
                except FALLBACK_ERRORS:
                    continue
            raise InferenceUnavailable("利用できるEmbeddingモデルがありません")

        return await self._submit(request, run)
