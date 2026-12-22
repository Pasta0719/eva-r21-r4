from __future__ import annotations

import re
import time
from contextlib import aclosing
from statistics import fmean

from ..kernel import now
from .backends import InferenceRequest, InferenceUnavailable, structured
from .router import FALLBACK_ERRORS

SCHEMA = {"type": "object", "properties": {"answer": {"type": "integer"}},
          "required": ["answer"], "additionalProperties": False}

TASKS = [
    ("chat", "『とうきょう』を漢字で答えてください。説明は不要です。", "東京", None, 72),
    ("think", "1から30までの偶数の和を数字だけで答えてください。", "240", None, 72),
    ("extract", "12 と 19 の和を JSON の整数フィールド answer で返してください。", 31, SCHEMA, 96),
    ("research", "資料3本は一次資料を1本ずつ引用し、そのうち2本は同じ一次資料を引用します。異なる一次資料は最大何本ですか。数字だけで答えてください。",
     "2", None, 96),
]


async def benchmark(router, key):
    model = router.store.get("model_registry", key)
    if not model or not model.get("availability"):
        raise InferenceUnavailable("計測対象が接続されていません")
    backend = router.registry.backends[model["backend_id"]]
    caps = model["capabilities"]
    if not caps.get("chat") and caps.get("embed"):
        started = time.perf_counter()
        vectors = await backend.embed(model["model_id"], ["りんご", "りんご", "新幹線"])
        from ..memory import similarity
        same = similarity(vectors[0], vectors[1])
        other = similarity(vectors[0], vectors[2])
        result = {"task_quality_scores": {"embed": float(same > other)}, "dimensions": len(vectors[0]),
                  "response_latency": time.perf_counter() - started, "tested_at": now()}
        router.store.put("model_benchmarks", key, result)
        return result
    metrics = []
    machine = router.resources.sample()
    ram_before = machine["ram_used_gib"]
    vram_before = sum(g["used_gib"] for g in machine["gpus"])
    for task, prompt, expected, schema, budget in TASKS:
        request = InferenceRequest(task, [{"role": "user", "content": prompt}], model_preference=key,
                                   response_schema=schema, priority=4, token_budget=budget, timeout=110,
                                   context={"benchmark": True})

        async def measure(req):
            start = time.perf_counter()
            elapsed_first = None
            chunks = []
            try:
                if caps.get("stream"):
                    async with aclosing(backend.stream(model["model_id"], req, caps)) as stream:
                        async for chunk in stream:
                            if elapsed_first is None:
                                elapsed_first = time.perf_counter() - start
                            chunks.append(chunk)
                    output = "".join(chunks)
                    if req.response_schema:
                        output = structured(output, req.response_schema)
                else:
                    output = await backend.generate(model["model_id"], req, caps)
                actual = output["answer"] if req.response_schema else output.strip().strip("。 .")
                if isinstance(actual, str) and isinstance(expected, str) and expected.isdecimal():
                    numbers = re.findall(r"\d+", actual)
                    if len(numbers) == 1:
                        actual = numbers[0]
                return {"correct": actual == expected, "duration": time.perf_counter() - start,
                        "first": elapsed_first, "chunks": len(chunks), "chars": sum(map(len, chunks)),
                        "structured": bool(req.response_schema), "failed": False, "answer": str(actual)[:140]}
            except FALLBACK_ERRORS as exc:
                return {"correct": False, "duration": time.perf_counter() - start, "first": elapsed_first,
                        "chars": 0, "chunks": 0, "structured": False, "failed": True, "error": type(exc).__name__}

        metrics.append((task, await router._submit(request, measure)))
    times = [row["first"] for _, row in metrics if row["first"] is not None]
    try:
        loaded = await backend.loaded() if backend.kind == "ollama" else None
    except FALLBACK_ERRORS:
        loaded = None
    machine = router.resources.sample()
    result = {
        "task_quality_scores": {task: float(row["correct"]) for task, row in metrics},
        "task_results": dict(metrics),
        "generation_speed": fmean(row["chars"] / max(.01, row["duration"]) for _, row in metrics),
        "generation_speed_unit": "characters/s",
        "response_latency": fmean(row["duration"] for _, row in metrics),
        "first_token_latency": fmean(times) if times else 0.,
        "structured_output_success_rate": float(next(row["structured"] for task, row in metrics if task == "extract")),
        "failure_rate": fmean(row["failed"] for _, row in metrics),
        "machine_ram_delta_gib": machine["ram_used_gib"] - ram_before,
        "machine_vram_delta_gib": sum(g["used_gib"] for g in machine["gpus"]) - vram_before,
        "measured_memory": loaded.get(model["model_id"]) if loaded else None,
        "tested_at": now(),
    }
    router.store.put("model_benchmarks", key, result)
    latest = router.store.get("model_registry", key, model)
    router.store.put("model_registry", key, {**latest, **{name: result[name] for name in (
        "task_quality_scores", "generation_speed", "response_latency", "structured_output_success_rate", "measured_memory")}})
    return result
