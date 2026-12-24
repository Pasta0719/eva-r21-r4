"""Compare Qwen and Glimmer on EVA-shaped tasks, criteria fixed first.

Talks to the two loopback servers directly (Qwen LAMQ on 8000,
Glimmer llama-server on 18082), so it can run while EVA itself is
stopped.  Because VRAM holds one model at a time, run it once per
server and merge, or run with both up on a machine where they fit:

    python Compare-Models.py --only qwen    > compare-qwen.json
    python Compare-Models.py --only glimmer > compare-glimmer.json
    python Compare-Models.py --merge compare-qwen.json compare-glimmer.json

Judgement criteria (fixed before measuring, see GLIMMER-JA.md):
speed = generation tok/s and prompt tok/s; quality = deterministic
checks below (exact JSON values, ordering, condition matching).
A model is worth routing research to only if its quality score is
at least Qwen's and its long-prompt speed is higher; a tie keeps
Qwen (no switching cost paid for nothing).
"""
import argparse
import json
import sys
import time
import urllib.request

SERVERS = {
    "qwen": ("http://127.0.0.1:8000/v1", "qwen4-35b-a3b"),
    "glimmer": ("http://127.0.0.1:18082/v1", "muse-glimmer-1.5-iq3s"),
}

# EVA-shaped tasks with answers checkable without a judge model.
TASKS = [
    {
        "id": "procedure_order",
        "prompt": ("手順の順序を直してください。制約: AはBより前、CはAより前、"
                   "DはBより後。手順はA,B,C,Dです。"
                   "JSONのみで {\"order\":[\"C\",\"A\",\"B\",\"D\"]} の形で答えてください。"),
        "expect": {"order": ["C", "A", "B", "D"]},
    },
    {
        "id": "condition_match",
        "prompt": ("資料1: 対象は18歳以上で、同意書がある場合のみ参加できる。"
                   "資料2: 参加者は17歳で同意書がある。"
                   "参加できるか、JSONのみで {\"eligible\":false} の形で答えてください。"),
        "expect": {"eligible": False},
    },
    {
        "id": "extract_fields",
        "prompt": ("次の文から数値を抜き出してください: 試験では対象者42名に"
                   "10mgを14日間投与した。JSONのみで "
                   "{\"subjects\":42,\"dose_mg\":10,\"days\":14} の形で答えてください。"),
        "expect": {"subjects": 42, "dose_mg": 10, "days": 14},
    },
    {
        "id": "failure_structure",
        "prompt": ("失敗記録: 検索0件が3回、候補ページ読込失敗が2回、"
                   "根拠付け失敗が1回。最も多い失敗をJSONのみで "
                   "{\"top\":\"検索0件\",\"count\":3} の形で答えてください。"),
        "expect": {"top": "検索0件", "count": 3},
    },
]


def long_prompt():
    # ~6000 tokens of experience-log-shaped text: measures prompt
    # ingestion, the axis where Glimmer measured ~4x Qwen.
    lines = [f"経験{i}: 活動=research 結果={'成功' if i % 3 else '失敗'} "
             f"所要={30 + i % 90}秒 資料={i % 7}件" for i in range(400)]
    return ("以下は経験ログです。失敗の回数を数えて、JSONのみで "
            "{\"failures\":整数} の形で答えてください。\n" + "\n".join(lines))


def call(base, model, prompt, max_tokens=1024):
    body = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0,
        # Same low setting EVA runs with; Glimmer's template default
        # (high) spends the whole budget thinking and returns empty
        # content, which would measure the budget, not the model.
        "reasoning_effort": "low",
        "chat_template_kwargs": {"reasoning_strength": "low"},
    }).encode()
    request = urllib.request.Request(
        base + "/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=300) as response:
        data = json.loads(response.read())
    seconds = time.monotonic() - start
    usage = data.get("usage") or {}
    text = data["choices"][0]["message"]["content"]
    return text, seconds, usage


def parse_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end < start:
        return None
    try:
        return json.loads(text[start:end + 1])
    except ValueError:
        return None


def run(name):
    base, model = SERVERS[name]
    rows = []
    tasks = TASKS + [{"id": "long_log_count", "prompt": long_prompt(),
                      "expect": {"failures": 134}}]
    for task in tasks:
        row = {"model": name, "task": task["id"]}
        try:
            text, seconds, usage = call(base, model, task["prompt"])
            answer = parse_json(text)
            row.update(ok=answer == task["expect"], answer=answer,
                       seconds=round(seconds, 2),
                       prompt_tokens=usage.get("prompt_tokens"),
                       completion_tokens=usage.get("completion_tokens"))
            if usage.get("completion_tokens") and seconds:
                row["generation_tok_s"] = round(
                    usage["completion_tokens"] / seconds, 1)
        except Exception as exc:  # server swapped out / not started
            row.update(ok=False, error=f"{type(exc).__name__}: {exc}")
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), file=sys.stderr)
    score = sum(row["ok"] for row in rows)
    return {"model": name, "score": score, "of": len(rows), "rows": rows}


def merge(paths):
    results = {}
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        results[data["model"]] = data
    for name, data in results.items():
        speeds = [r["generation_tok_s"] for r in data["rows"]
                  if r.get("generation_tok_s")]
        print(f"{name}: quality {data['score']}/{data['of']}, "
              f"generation tok/s {speeds}")
    if {"qwen", "glimmer"} <= set(results):
        q, g = results["qwen"], results["glimmer"]
        verdict = ("Glimmerを研究経路に使う価値あり"
                   if g["score"] >= q["score"] else
                   "品質でQwenが上。切り替え費用に見合わない")
        print(f"判定（事前固定基準）: {verdict}")
    return 0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", choices=sorted(SERVERS))
    parser.add_argument("--merge", nargs="+")
    args = parser.parse_args()
    if args.merge:
        return merge(args.merge)
    names = [args.only] if args.only else sorted(SERVERS)
    out = [run(name) for name in names]
    print(json.dumps(out[0] if len(out) == 1 else out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
