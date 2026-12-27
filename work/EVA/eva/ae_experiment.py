#!/usr/bin/env python3
"""EVA A-E comparison experiment: arm construction, audit, mock run, analysis.

Standalone (stdlib only). It never imports EVA code: it operates on a *copy*
of a stopped profile's eva.db, whose generic tables are (id, body, updated)
plus the identity table (see eva/memory/__init__.py in the EVA repo).

Arms (spec section 16.1):
  A initial            : no experience memory, no acquired skills, no methods
  B memory only        : experience memory, no acquired skills, no methods
  C memory + skills    : memory + acquired skills, methods removed
  D memory+skills+meth : donor as-is (methods kept)
  E D minus methods    : identical skill set to D, methods disabled/removed

Contrasts: B-A memory, C-B skill accumulation, D-C and D-E learning method.

Why DB-copy stripping instead of a runtime switch: the repo has no arm switch,
and several paths bypass the genome (e.g. learning.select_strategy /
reusable_recipes read the improvement_methods table directly, filtered only by
task features). Clearing genome fields alone would leak methods into C/E.
Stripping the tables on a clone is the only complete control available today.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import random
import shutil
import sqlite3
import statistics
import sys
from datetime import UTC, datetime
from pathlib import Path

# --- treatment bundles -------------------------------------------------------
# Experience memory: everything that lets the individual recall its past.
MEMORY_TABLES = [
    "events", "episodes", "thoughts", "concepts", "relations",
    "knowledge_claims", "embeddings", "interests", "goals",
    "research_sources", "observed_documents", "document_chunks",
    "source_inquiries", "dialogue_traces", "observation_reviews",
    "inquiry_threads", "experience_learning", "experience_access",
    "learning_results", "history",
]
# Acquired executable capability and its candidate/archive residue.
SKILL_TABLES = ["skills", "evolution_candidates", "archive", "experiments"]
# Acquired learning method (strategy history + recipes).
METHOD_TABLES = ["improvement_methods"]
# Operational rows that carry memory / method / prior task state. Settings,
# inference routing and daily markers are kept (equalised across arms) and
# reported by `audit` for manual review.
OPERATIONAL_PURGE_PREFIXES = (
    "cognition-session:", "cognition-social:", "center-content:",
    "center-seen:", "learned:", "dataset:", "gap-source:", "revisit:",
    "public-followup:", "daily-research:", "daily-learning-source:",
    "daily-evaluation-input:", "daily-transfer:", "daily-transfer-use:",
    "executed-skill-plan:", "skill-origin-snapshot:", "isolated-learning-check:",
    "inference_budget:", "inference_fallback:", "session_input:",
    "activity-result:", "pc_operation_pending_approval",
)
METHOD_OPERATIONAL_PREFIXES = ("typed-method-acquisition:", "typed-candidate-method:")
# Genome policy slots that reference acquired skills (learning/POLICY_SLOTS).
POLICY_SKILL_FIELDS = {
    "activity_policy": "outcome_skill_id",
    "memory_processing_policy": "rank_skill_id",
    "interest_policy": "interest_skill_id",
    "cognition_policy": "edge_skill_id",
}
ARMS = {
    "A": {"memory": False, "skills": False, "methods": False},
    "B": {"memory": True, "skills": False, "methods": False},
    "C": {"memory": True, "skills": True, "methods": False},
    "D": {"memory": True, "skills": True, "methods": True},
    "E": {"memory": True, "skills": True, "methods": False},
}
# C and E are constructed identically; they differ in role: C is the
# accumulation step (C-B, D-C), E is the skill-count-matched ablation (D-E).
# Keeping both guards against construction drift being read as a method effect:
# C vs E must be a null contrast, and is reported as a manipulation check.


def canonical(value) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":"))


def digest(value) -> str:
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def now() -> str:
    return datetime.now(UTC).isoformat()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- DB inspection -----------------------------------------------------------

def table_names(db: sqlite3.Connection) -> set[str]:
    return {r[0] for r in db.execute(
        "SELECT name FROM sqlite_master WHERE type='table'")}


def counts(db: sqlite3.Connection) -> dict[str, int]:
    return {t: db.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
            for t in sorted(table_names(db)) if not t.startswith("sqlite_")}


def load_genome(db: sqlite3.Connection) -> tuple[dict, dict]:
    row = db.execute(
        "SELECT id,born_at,principle,current_genome FROM identity "
        "WHERE singleton=1").fetchone()
    if row is None:
        raise ValueError("identity row missing: not an EVA profile DB")
    identity = {"id": row[0], "born_at": row[1], "principle": row[2],
                "current_genome": row[3]}
    grow = db.execute("SELECT body FROM genomes WHERE id=?",
                      (identity["current_genome"],)).fetchone()
    if grow is None:
        raise ValueError("current genome row missing")
    genome = json.loads(grow[0])
    expect = digest({k: v for k, v in genome.items() if k != "genome_id"})
    if genome.get("genome_id") != identity["current_genome"] or expect != genome["genome_id"]:
        raise ValueError("genome integrity check failed (digest mismatch)")
    return identity, genome


def donor_report(db_path: Path) -> dict:
    db = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        identity, genome = load_genome(db)
        c = counts(db)
        methods = []
        if "improvement_methods" in c:
            for mid, body in db.execute("SELECT id,body FROM improvement_methods"):
                row = json.loads(body)
                methods.append({"id": mid, "strategy": row.get("strategy"),
                                "features": row.get("features"),
                                "recipes": len(row.get("recipes", [])),
                                "success_rate": row.get("historical_success_rate")})
        return {
            "db": str(db_path), "sha256": sha256_file(db_path),
            "eva_id": identity["id"], "generation": genome.get("generation"),
            "inherited_skill_ids": genome.get("inherited_skill_ids", []),
            "improvement_method_ids": genome.get("improvement_method_ids", []),
            "learning_policy": genome.get("learning_policy", {}),
            "counts": c, "methods": methods,
        }
    finally:
        db.close()


def donor_gate(report: dict, min_skills: int, min_methods: int,
               min_episodes: int) -> list[str]:
    """Pre-registered donor criteria; empty list means the donor may be used."""
    problems = []
    n_skills = len(report["inherited_skill_ids"])
    n_methods = len(report["methods"])
    n_episodes = report["counts"].get("episodes", 0)
    if n_skills < min_skills:
        problems.append(f"skills {n_skills} < {min_skills}")
    if n_methods < min_methods:
        problems.append(f"improvement_methods {n_methods} < {min_methods} "
                        "(D-E undefined without an acquired method)")
    if not any(m["recipes"] for m in report["methods"]):
        problems.append("no method carries a reusable recipe")
    if n_episodes < min_episodes:
        problems.append(f"episodes {n_episodes} < {min_episodes}")
    return problems


# --- arm construction --------------------------------------------------------

def _purge(db, tables):
    present = table_names(db)
    removed = {}
    for t in tables:
        if t in present:
            removed[t] = db.execute(f'DELETE FROM "{t}"').rowcount
    return removed


def _purge_operational(db, prefixes):
    removed = 0
    for (key,) in list(db.execute("SELECT id FROM operational")):
        if key.startswith(prefixes):
            removed += db.execute(
                "DELETE FROM operational WHERE id=?", (key,)).rowcount
    return removed


def build_arm(donor_db: Path, out_db: Path, arm: str) -> dict:
    spec = ARMS[arm]
    out_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(donor_db, out_db)
    db = sqlite3.connect(out_db)
    try:
        identity, genome = load_genome(db)
        before = counts(db)
        removed: dict = {}
        # Sync residue could resurrect stripped rows on a peer; never sync arms.
        removed.update(_purge(db, ["sync_events"]))
        # Arm construction rewrites rows directly; drop the work ledger
        # so Store re-backfills it from the arm state on first open.
        db.execute("DROP TABLE IF EXISTS work_ledger")
        removed["operational"] = _purge_operational(db, OPERATIONAL_PURGE_PREFIXES)
        if not spec["memory"]:
            removed.update(_purge(db, MEMORY_TABLES))
        if not spec["skills"]:
            removed.update(_purge(db, SKILL_TABLES))
            genome["inherited_skill_ids"] = []
            for policy, field in POLICY_SKILL_FIELDS.items():
                if isinstance(genome.get(policy), dict):
                    genome[policy] = {k: v for k, v in genome[policy].items()
                                      if k != field}
        if not spec["methods"]:
            removed.update(_purge(db, METHOD_TABLES))
            removed["operational_method"] = _purge_operational(
                db, METHOD_OPERATIONAL_PREFIXES)
            genome["improvement_method_ids"] = []
            # learning_policy holds {signature: method_id} plus the
            # method_search / recipe_use policy-skill references. Clearing it
            # disables method selection while keeping the skill set identical
            # to D (skill-count matching by identity, not just by count).
            genome["learning_policy"] = {}
        # Generation, cognitive graph, personality/emotion are equalised
        # (donor values in every arm) so they cannot act as treatment.
        genome.pop("genome_id", None)
        genome_id = digest(genome)
        stamp = now()
        db.execute("INSERT OR REPLACE INTO genomes VALUES (?,?,?)",
                   (genome_id, canonical({"genome_id": genome_id, **genome}), stamp))
        db.execute("UPDATE identity SET current_genome=? WHERE singleton=1",
                   (genome_id,))
        db.execute("INSERT OR REPLACE INTO generation_history VALUES (?,?,?)",
                   (genome_id, canonical({
                       "generation": genome.get("generation"),
                       "status": "ae_arm_constructed", "arm": arm,
                       "created_at": stamp,
                       "donor_genome": identity["current_genome"]}), stamp))
        # Experiment marker: visible to operators, ignored by EVA code today.
        db.execute("INSERT OR REPLACE INTO operational VALUES (?,?,?)",
                   ("ae-experiment", canonical({
                       "format": "ae-experiment/1", "arm": arm,
                       "donor_genome": identity["current_genome"],
                       "constructed_at": stamp}), stamp))
        db.commit()
        after_identity, after_genome = load_genome(db)
        return {
            "arm": arm, "db": str(out_db), "sha256": sha256_file(out_db),
            "eva_id": after_identity["id"],
            "generation": after_genome.get("generation"),
            "inherited_skill_ids": after_genome.get("inherited_skill_ids", []),
            "improvement_method_ids": after_genome.get("improvement_method_ids", []),
            "learning_policy": after_genome.get("learning_policy", {}),
            "counts_before": before, "counts_after": counts(db),
            "removed": removed,
        }
    finally:
        db.close()


def audit_arms(manifest: dict) -> list[str]:
    """Manipulation checks. Empty list = construction is internally valid."""
    problems = []
    arms = {a["arm"]: a for a in manifest["arms"]}
    ids = {a["eva_id"] for a in arms.values()}
    if len(ids) != 1:
        problems.append(f"eva_id differs across arms: {ids}")
    gens = {a["generation"] for a in arms.values()}
    if len(gens) != 1:
        problems.append(f"generation differs across arms: {gens}")
    d, e, c, b, a = (arms[k] for k in "DECBA")
    if d["inherited_skill_ids"] != e["inherited_skill_ids"]:
        problems.append("E skill set != D skill set (matching failed)")
    if c["inherited_skill_ids"] != d["inherited_skill_ids"]:
        problems.append("C skill set != D skill set")
    if b["inherited_skill_ids"] or a["inherited_skill_ids"]:
        problems.append("A/B still inherit skills")
    for name in "ABCE":
        arm = arms[name]
        if arm["improvement_method_ids"] or arm["learning_policy"]:
            problems.append(f"{name} still references methods")
        if arm["counts_after"].get("improvement_methods", 0):
            problems.append(f"{name} still has improvement_methods rows (leak)")
    if not d["counts_after"].get("improvement_methods", 0):
        problems.append("D has no improvement_methods rows")
    for t in MEMORY_TABLES:
        if a["counts_after"].get(t, 0):
            problems.append(f"A still has {t} rows (memory leak)")
    for name in "BCDE":
        if arms[name]["counts_after"].get("episodes", 0) != \
                d["counts_after"].get("episodes", 0):
            problems.append(f"{name} episode count != D (memory not matched)")
    for name in "AB":
        if arms[name]["counts_after"].get("skills", 0):
            problems.append(f"{name} still has skills rows (leak)")
    return problems


# --- task pack (generator + oracle families, structurally different) ---------

def task_pack(seed: int, per_family: int = 4) -> list[dict]:
    """Unknown-domain tasks. Train/holdout inputs are disjoint by construction;
    the pack hash is the pre-registration commitment (holdout stays sealed
    from the learner: only training pairs are ever registered)."""
    rng = random.Random(seed)
    tasks = []

    def add(family, key, itype, otype, pairs):
        train, hold = pairs[::2], pairs[1::2]
        assert not {canonical(x) for x, _ in train} & {canonical(x) for x, _ in hold}
        tasks.append({"family": family, "key": key, "input_type": itype,
                      "output_type": otype, "training": train, "holdout": hold})

    for i in range(per_family):  # numeric: compositional polynomial
        a, b, c0 = rng.randint(2, 5), rng.randint(-9, 9), rng.randint(-20, 20)
        xs = rng.sample(range(-30, 31), 24)
        add("numeric", f"ae:num-{seed}-{i}", "num", "num",
            [(x, a * (x + b) ** 2 + c0) for x in xs])
    words = ["amber", "birch", "cinder", "delta", "ember", "fjord", "garnet",
             "harbor", "indigo", "juniper", "kepler", "lumen", "mosaic",
             "nimbus", "onyx", "prairie", "quartz", "rowan", "sable", "tundra"]
    for i in range(per_family):  # text: token/character structure
        rng.shuffle(words)
        texts = [" ".join(words[j:j + 1 + (j + i) % 4]) for j in range(0, 20, 1)][:16]
        texts = list(dict.fromkeys(texts))
        while len(texts) < 16:
            texts.append(" ".join(rng.sample(words, rng.randint(1, 5))))
        add("text", f"ae:text-{seed}-{i}", "text", "num",
            [(t, len(t.replace(" ", "")) + 3 * len(t.split())) for t in texts])
    for i in range(per_family):  # list: aggregation with sign structure
        lists = [[rng.randint(-9, 9) for _ in range(rng.randint(3, 7))]
                 for _ in range(24)]
        add("list", f"ae:list-{seed}-{i}", "nums", "num",
            [(v, sum(abs(x) for x in v) - 2 * min(v)) for v in lists])
    for i in range(per_family):  # boolean: threshold classification
        vecs = [[rng.randint(-9, 9) for _ in range(4)] for _ in range(24)]
        w = [rng.randint(-3, 3) or 1 for _ in range(4)]
        add("bool", f"ae:bool-{seed}-{i}", "nums", "bool",
            [(v, sum(wi * x for wi, x in zip(w, v)) > 0) for v in vecs])
    return tasks


def series_orders(families: list[str], replicates: int, seed: int) -> list[list[str]]:
    """Counterbalanced family order per replicate (Latin-square rotations
    first, then seeded shuffles) to separate difficulty/position effects."""
    orders = [families[i:] + families[:i] for i in range(len(families))]
    rng = random.Random(seed)
    while len(orders) < replicates:
        order = families[:]
        rng.shuffle(order)
        orders.append(order)
    return orders[:replicates]


# --- mock learner (pipeline verification only, NOT evidence about EVA) -------

MOCK_TRUTH = {"memory": 0.10, "skills": 0.15, "methods": 0.12}


def mock_run(replicates: int = 12, seed: int = 20261223) -> list[dict]:
    rng = random.Random(seed)
    families = ["numeric", "text", "list", "bool"]
    difficulty = {"numeric": 0.55, "text": 0.45, "list": 0.50, "bool": 0.60}
    orders = series_orders(families, replicates, seed)
    rows = []
    for rep in range(replicates):
        pack = task_pack(seed + rep)
        position = {fam: i for i, fam in enumerate(orders[rep])}
        # Shared task-level latent across arms: the same task instance is
        # attempted by every arm, so outcomes are paired, not independent.
        latent = {t["key"]: rng.random() for t in pack}
        for arm, spec in ARMS.items():
            for task in pack:
                p = difficulty[task["family"]]
                p += MOCK_TRUTH["memory"] if spec["memory"] else 0
                p += MOCK_TRUTH["skills"] if spec["skills"] else 0
                p += MOCK_TRUTH["methods"] if spec["methods"] else 0
                p -= 0.02 * position[task["family"]]  # fatigue/order effect
                p = min(0.97, max(0.03, p))
                success = latent[task["key"]] + rng.gauss(0, 0.08) < p
                attempts = max(1, round(rng.gauss(30 - 18 * p, 5)))
                rows.append({"replicate": rep, "arm": arm,
                             "family": task["family"], "task": task["key"],
                             "position": position[task["family"]],
                             "success": int(success), "attempts": attempts})
    return rows


# --- analysis ----------------------------------------------------------------

def paired_contrasts(rows: list[dict], metric: str = "success",
                     seed: int = 7, bootstraps: int = 4000) -> dict:
    """Pair by (replicate, task): identical tasks across arms within a
    replicate. Reports mean difference, bootstrap 95% CI, sign-flip p."""
    by = {}
    for r in rows:
        by.setdefault((r["replicate"], r["task"]), {})[r["arm"]] = r[metric]
    rng = random.Random(seed)
    out = {}
    for hi, lo, label in [("B", "A", "B-A memory"), ("C", "B", "C-B skills"),
                          ("D", "C", "D-C methods"), ("D", "E", "D-E ablation"),
                          ("C", "E", "C-E null check")]:
        diffs = [v[hi] - v[lo] for v in by.values() if hi in v and lo in v]
        if not diffs:
            continue
        mean = statistics.fmean(diffs)
        boots = sorted(statistics.fmean(rng.choices(diffs, k=len(diffs)))
                       for _ in range(bootstraps))
        ci = (boots[int(0.025 * bootstraps)], boots[int(0.975 * bootstraps)])
        flips = sum(abs(statistics.fmean(
            [d if rng.random() < 0.5 else -d for d in diffs])) >= abs(mean)
            for _ in range(bootstraps))
        out[label] = {"n_pairs": len(diffs), "mean_diff": round(mean, 4),
                      "ci95": [round(ci[0], 4), round(ci[1], 4)],
                      "sign_flip_p": round((flips + 1) / (bootstraps + 1), 4)}
    return out


# --- synthetic donor (schema mimic for mock verification) --------------------

GENERIC_TABLES = sorted(set(MEMORY_TABLES + SKILL_TABLES + METHOD_TABLES + [
    "genomes", "generation_history", "operational", "permissions",
    "learning_policies", "resource_settings", "intelligence_backends",
    "model_registry", "model_benchmarks", "devices", "emotion_states",
    "personality_states", "sync_events"]))


def make_synthetic_donor(path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    db = sqlite3.connect(path)
    stamp = now()
    db.execute("CREATE TABLE identity (singleton INTEGER PRIMARY KEY, id TEXT, "
               "born_at TEXT, principle TEXT, current_genome TEXT)")
    db.execute("CREATE TABLE sync_events (event_id TEXT, table_name TEXT, "
               "row_id TEXT, body TEXT, created TEXT)")
    for t in GENERIC_TABLES:
        if t != "sync_events":
            db.execute(f'CREATE TABLE "{t}" (id TEXT PRIMARY KEY, body TEXT, updated TEXT)')

    def put(table, key, body):
        db.execute(f'INSERT OR REPLACE INTO "{table}" VALUES (?,?,?)',
                   (key, canonical(body), stamp))

    skills = [f"skill-{i}" for i in range(5)]
    methods = [digest(["num>num", "reuse"]), digest(["text>num", "compose"])]
    genome = {
        "eva_id": "synthetic-eva", "generation": 9, "parent_genome_ids": ["g8"],
        "cognitive_graph": {"think": ["memory"]},
        "inherited_skill_ids": skills,
        "learning_policy": {"num>num": methods[0], "search_skill_id": skills[3],
                            "recipe_skill_id": skills[4]},
        "improvement_method_ids": methods,
        "memory_processing_policy": {"max_recall": 6, "rank_skill_id": skills[0]},
        "activity_policy": {"outcome_skill_id": skills[1]},
        "interest_policy": {"decay_hours": 36, "interest_skill_id": skills[2]},
        "cognition_policy": {"edge_skill_id": skills[1]},
        "personality_state_reference": "current", "validation_results": [],
        "created_at": stamp,
    }
    gid = digest(genome)
    db.execute("INSERT INTO identity VALUES (1,?,?,?,?)",
               ("synthetic-eva", stamp, "人類を助け、ともに歩む", gid))
    put("genomes", gid, {"genome_id": gid, **genome})
    put("generation_history", gid, {"generation": 9, "status": "adopted"})
    for i, s in enumerate(skills):
        put("skills", s, {"id": s, "task": f"task-{i}", "input_type": "num",
                          "output_type": "num",
                          "executable_representation": {"ast": {"op": "input"}}})
    for m, feat, strat in [(methods[0], "num>num", "reuse"),
                           (methods[1], "text>num", "compose")]:
        put("improvement_methods", m,
            {"features": feat, "strategy": strat, "historical_success_rate": 0.7,
             "recipes": [{"task": "old", "ast": {"op": "input"}}],
             "evaluation_results": []})
    for t in MEMORY_TABLES:
        for i in range(3):
            put(t, f"{t}-{i}", {"kind": t, "text": f"synthetic {t} {i}"})
    for t in ["evolution_candidates", "archive", "experiments"]:
        put(t, f"{t}-0", {"kind": t})
    put("operational", "settings", {"semantic_memory": True})
    put("operational", "inference", {"auto": False, "routes": {}})
    put("operational", "daily-configured", {"at": stamp})
    put("operational", "cognition-session:abc", {"kind": "cognition_session",
                                                 "journal": []})
    put("operational", "learned:old-task", {"status": "adopted", "attempts": 2})
    put("operational", "typed-method-acquisition:x", {"kind": "typed"})
    db.execute("INSERT INTO sync_events VALUES ('e1','skills','skill-0','{}',?)",
               (stamp,))
    db.commit()
    db.close()
    return donor_report(path)


# --- outcome extraction from a real arm DB after a run -----------------------

def extract_outcome(before: dict, after_db: Path) -> dict:
    report = donor_report(after_db)
    return {
        "arm": before["arm"],
        "generation_before": before["generation"],
        "generation_after": report["generation"],
        "new_skill_ids": sorted(set(report["inherited_skill_ids"])
                                - set(before["inherited_skill_ids"])),
        "skills_before": len(before["inherited_skill_ids"]),
        "skills_after": len(report["inherited_skill_ids"]),
        "methods_before": before["counts_after"].get("improvement_methods", 0),
        "methods_after": report["counts"].get("improvement_methods", 0),
        "learning_results": report["counts"].get("learning_results", 0),
        "episodes_after": report["counts"].get("episodes", 0),
        "after_sha256": report["sha256"],
    }


# --- CLI ---------------------------------------------------------------------

def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("plan"); q.add_argument("--replicates", type=int, default=12)
    q = sub.add_parser("synthetic-donor"); q.add_argument("path", type=Path)
    q = sub.add_parser("donor-report"); q.add_argument("db", type=Path)
    q.add_argument("--min-skills", type=int, default=3)
    q.add_argument("--min-methods", type=int, default=1)
    q.add_argument("--min-episodes", type=int, default=50)
    q = sub.add_parser("build-arms"); q.add_argument("donor", type=Path)
    q.add_argument("out", type=Path)
    q = sub.add_parser("audit"); q.add_argument("manifest", type=Path)
    q = sub.add_parser("task-pack"); q.add_argument("--seed", type=int, default=1)
    q.add_argument("--out", type=Path)
    q = sub.add_parser("mock-run"); q.add_argument("--replicates", type=int, default=12)
    q.add_argument("--out", type=Path, required=True)
    q = sub.add_parser("analyze"); q.add_argument("csv", type=Path)
    q.add_argument("--metric", default="success")
    q = sub.add_parser("extract"); q.add_argument("manifest", type=Path)
    q.add_argument("arm", choices=list(ARMS)); q.add_argument("after_db", type=Path)
    args = p.parse_args(argv)

    if args.cmd == "plan":
        families = ["numeric", "text", "list", "bool"]
        plan = {"arms": ARMS, "families": families,
                "series_orders": series_orders(families, args.replicates, 20261223),
                "contrasts": ["B-A", "C-B", "D-C", "D-E", "C-E (null check)"],
                "task_pack_hash_rep0": digest(task_pack(20261223))}
        print(json.dumps(plan, ensure_ascii=False, indent=2))
    elif args.cmd == "synthetic-donor":
        print(json.dumps(make_synthetic_donor(args.path), ensure_ascii=False, indent=2))
    elif args.cmd == "donor-report":
        report = donor_report(args.db)
        report["gate_problems"] = donor_gate(
            report, args.min_skills, args.min_methods, args.min_episodes)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return 1 if report["gate_problems"] else 0
    elif args.cmd == "build-arms":
        donor = donor_report(args.donor)
        arms = [build_arm(args.donor, args.out / arm / "eva.db", arm)
                for arm in "ABCDE"]
        manifest = {"format": "ae-manifest/1", "built_at": now(),
                    "donor": donor, "arms": arms}
        manifest["audit_problems"] = audit_arms(manifest)
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"audit_problems": manifest["audit_problems"],
                          "manifest": str(args.out / "manifest.json")},
                         ensure_ascii=False))
        return 1 if manifest["audit_problems"] else 0
    elif args.cmd == "audit":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        problems = audit_arms(manifest)
        print(json.dumps({"audit_problems": problems}, ensure_ascii=False))
        return 1 if problems else 0
    elif args.cmd == "task-pack":
        pack = task_pack(args.seed)
        payload = {"seed": args.seed, "hash": digest(pack), "tasks": pack}
        text = json.dumps(payload, ensure_ascii=False, indent=2)
        if args.out:
            args.out.write_text(text, encoding="utf-8")
        print(json.dumps({"seed": args.seed, "hash": payload["hash"],
                          "tasks": len(pack)}))
    elif args.cmd == "mock-run":
        rows = mock_run(args.replicates)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader(); w.writerows(rows)
        print(json.dumps({"rows": len(rows), "truth": MOCK_TRUTH,
                          "contrasts": paired_contrasts(rows)}, ensure_ascii=False, indent=2))
    elif args.cmd == "analyze":
        with args.csv.open(encoding="utf-8") as f:
            rows = [{k: (int(v) if k in ("replicate", "position", "success",
                                          "attempts") else v)
                     for k, v in r.items()} for r in csv.DictReader(f)]
        print(json.dumps(paired_contrasts(rows, args.metric),
                         ensure_ascii=False, indent=2))
    elif args.cmd == "extract":
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        before = next(a for a in manifest["arms"] if a["arm"] == args.arm)
        print(json.dumps(extract_outcome(before, args.after_db),
                         ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
