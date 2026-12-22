"""New paired holdout: Unicode expansion exposes a false ASCII-only shortcut."""
import asyncio
import json
from pathlib import Path

from eva.app import EVA
from eva.dsl import execute
from eva.learning import Task

FIXTURE = Path(__file__).resolve().parents[1] / "audit" / "CP03-TRANSFER-FIXTURE.json"
def _make(data, name, kind, oracle):
    return Task("audit:" + name, name, "text", kind,
                [(x, oracle(x)) for x in data[name + "_train"]],
                [(x, oracle(x)) for x in data[name + "_holdout"]])


async def run(root):
    d = json.loads(FIXTURE.read_text(encoding="utf-8"))
    # Label logic is explicit test oracle. The trainer receives only sample pairs.
    lower = lambda x: x.strip().lower()
    count = lambda x: len(lower(x))
    a = _make(d, "base", "text", lower)
    b = _make(d, "transfer", "num", count)
    novelty = [set(d[k]) for k in ("base_train", "base_holdout", "transfer_train",
                                  "transfer_holdout", "application_only")]
    assert len(set.union(*novelty)) == sum(map(len, novelty))
    app = EVA(root / "existing" / "eva.db", root / "existing" / "sandbox")
    cold = EVA(root / "cold" / "eva.db", root / "cold" / "sandbox")
    try:
        before = app.store.genome()["generation"]
        baseline = await cold.evolution.improve(b)
        learnt = await app.evolution.improve(a)
        assert learnt["status"] == "adopted"
        a_key = app.store.genome()["inherited_skill_ids"][-1]
        reuse = await app.evolution.improve(b)
        result = {"cold_status": baseline["status"], "cold_holdout": baseline["holdout_score"],
                  "reused_status": reuse["status"], "reused_holdout": reuse["holdout_score"],
                  "internal_cold": reuse.get("comparison_without_inherited"),
                  "inherited_dependency": a_key in reuse.get("used_skills", []),
                  "independent_application_correct": 0, "independent_application_total": len(d["application_only"]),
                  "app_trace_count": 0, "isolated_missing_dependency_rejected": False,
                  "generations_traversed": app.store.genome()["generation"] - before}
        if reuse["status"] == "adopted":
            sid = app.store.genome()["inherited_skill_ids"][-1]
            for x in d["application_only"]:
                value = app.use_skill_for_user(sid, x)
                result["independent_application_correct"] += (value == count(x))
            raw = app.evolution.inherited()[sid]
            try:
                execute(raw, d["application_only"][0], {})
            except ValueError:
                result["isolated_missing_dependency_rejected"] = True
            result["app_trace_count"] = len([row for _,row in app.store.rows("episodes",50,kind="skill_application")
                                              if row.get("provenance",{}).get("skill_id") == sid])
        return result
    finally:
        await cold.close()
        await app.close()


def test_new_text_ability_use_gate(tmp_path):
    result = asyncio.run(run(tmp_path))
    assert result["reused_status"] == "adopted"
    assert result["reused_holdout"] == 1.0
    assert result["inherited_dependency"]
    assert result["independent_application_correct"] == result["independent_application_total"] == 6
    assert result["app_trace_count"] == 6
    assert result["isolated_missing_dependency_rejected"]
    assert result["generations_traversed"] == 2
    assert result["cold_status"] == "rejected"
