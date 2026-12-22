from collections import Counter

import numpy as np
import pytest

from eva.cognition import Workspace
from eva.emotion import update
from eva.evolution import stagnation
from eva.kernel import PRINCIPLE, CognitiveEvent, now
from eva.memory import Knowledge, Store, index, search
from eva.resources import Resources


@pytest.fixture
def store(tmp_path):
    store = Store(tmp_path / "eva.db")
    yield store
    store.close()


def process(workspace, text, kind="observation"):
    key = workspace.observe(text, kind=kind)
    row = workspace.store.get("events", key)
    return workspace.process(row)


def test_identity_restart(tmp_path):
    path = tmp_path / "eva.db"
    first = Store(path)
    original = first.identity(), first.genome()
    first.close()
    later = Store(path)
    assert (later.identity(), later.genome()) == original
    assert later.identity()["principle"] == PRINCIPLE
    assert later.db.execute("PRAGMA journal_mode").fetchone()[0] == "wal"
    later.close()


def test_event_generates_specialized_candidates(store):
    workspace = Workspace(store)
    candidates = process(workspace, "光合成と日射量")
    assert {item.origin_module for item in candidates} >= {"Curiosity", "Planning", "Prediction"}
    assert len({item.hypothesis for item in candidates}) == len(candidates)
    assert store.rows("thoughts")
    assert not store.rows("events", status="pending")


def test_experience_changes_interests_and_goals(store):
    w = Workspace(store)
    process(w, "月面基地の居住区")
    before = set(dict(store.rows("interests")))
    process(w, "推論処理と計算資源")
    after = set(dict(store.rows("interests")))
    assert before < after
    goals = store.rows("goals")
    assert len(goals) == 2
    seed, goal = goals[0]
    w.change_goal(seed, "split", "関係する一次資料を読む")
    child, = store.get("goals", seed)["dependencies"]
    assert child != seed
    w.change_goal(seed, "merge", other_id=child)
    assert store.get("goals", child)["status"] == "abandoned"
    assert store.get("goals", seed)["description"] == goal["description"]


def test_repetition_penalty_accounts_for_new_grounding(store):
    from dataclasses import asdict
    w = Workspace(store)
    candidate = asdict(process(w, "木材の乾燥条件を確認したい")[0])
    features = w.features(candidate, store.get("emotion_states", "current"), 0.)
    w.finish(candidate.copy(), features, gain=.05, quality=.4, cost=.1)
    assert w.duplicate(candidate) > .95
    assert w.duplicate({**candidate, "grounding": "a new source or new evidence"}) < .75


def test_bandit_learns_from_measured_rewards_and_persists(store):
    w = Workspace(store)
    context = np.full(w.bandit.dimensions, .7)
    for _ in range(24):
        w.bandit.update("research", context, .97)
        w.bandit.update("wait", context, .08)
    bandit = Workspace(store).bandit
    pair = [({"proposed_activity": kind, "priority": 0}, context) for kind in ("research", "wait")]
    picks = Counter(bandit.choose(pair)[0]["proposed_activity"] for _ in range(25))
    assert picks["research"] >= 22
    assert bandit.state("research")[2] == 24


def test_graph_diffuses_activation_with_distance(store):
    knowledge = Knowledge(store)
    a, b, c = [knowledge.concept(name) for name in ("センサー", "温度", "断熱")]
    knowledge.connect(a, b, "measures", .8, .9)
    knowledge.connect(b, c, "depends_on", .8, .9)
    assert knowledge.activate([a]) == [a, b, c]
    values = [store.get("concepts", key)["activation"] for key in (a, b, c)]
    assert values[0] > values[1] > values[2] > 0


def test_conflicting_claims_keep_both_sources(store):
    knowledge = Knowledge(store)
    left = knowledge.claim("温室", "夜間計測", "23 ℃", kind="fact", confidence=.75,
                           provenance={"url": "https://example.org/a"}, evidence="23 ℃")
    right = knowledge.claim("温室", "夜間計測", "27 ℃", kind="inference", confidence=.55,
                            provenance={"url": "https://example.org/b"}, evidence="27 ℃")
    assert store.get("knowledge_claims", left)["contradictions"] == [right]
    assert store.get("knowledge_claims", right)["provenance"]["url"].endswith("/b")
    assert store.rows("events", event_type="contradiction")


def test_stagnation_needs_outcomes_and_bias(store):
    stagnant = [{"kind": "thought", "reward": .2, "duplicate": .8}] * 10
    assert stagnation(stagnant)
    assert not stagnation(stagnant[:2])
    assert not stagnation([{**row, "reward": .8} for row in stagnant])
    from eva.learning import select_strategy
    from eva.evolution import initial_tasks
    task = next(initial_tasks())
    assert select_strategy(store, task, False, True) == "novelty"
    assert select_strategy(store, task, False, False) == "compose"


def test_emotion_persists(tmp_path):
    path = tmp_path / "eva.db"
    store = Store(path)
    recorded = update(store, success=.95, novelty=.75, social=1.)
    store.close()
    store = Store(path)
    assert store.get("emotion_states", "current") == recorded
    store.close()


def test_emotion_influences_choice_features(store):
    from dataclasses import asdict
    workspace = Workspace(store)
    candidate = asdict(process(workspace, "計測成果を共有", kind="learning_result")[-1])
    candidate["proposed_activity"] = "dialogue"
    baseline = store.get("emotion_states", "current")
    result = update(store, success=.95, social=1.)
    assert workspace.features(candidate, result, 0)[-1] > workspace.features(candidate, baseline, 0)[-1]
    store.put("thoughts", candidate["id"], candidate)
    chosen, _ = workspace.choose({"dialogue"})
    assert chosen["hypothesis"] == candidate["hypothesis"]


def test_resource_mode_changes_runtime_budgets(store):
    resources = Resources(store)
    try:
        resources.configure("LOW")
        low = resources.budget()
        resources.configure("MAX")
        high = resources.budget()
        assert low.think_interval > high.think_interval
        assert low.observe_interval > high.observe_interval
        assert low.inference_workers <= high.inference_workers
        assert store.identity()["principle"] == PRINCIPLE
    finally:
        resources.close()


def test_embedding_spaces_do_not_mix(store):
    a = store.episode("observation", "モーターの冷却条件")
    b = store.episode("observation", "温室の乾燥条件")
    index(store, a, "model:g1:2", [1, 0])
    index(store, b, "model:g2:3", [1, 0, 0])
    assert [row["id"] for row in search(store, "", space="model:g1:2", embedded=[1, 0])] == [a]
    assert [row["id"] for row in search(store, "", space="model:g2:3", embedded=[1, 0, 0])] == [b]
    assert not search(store, "", space="model:g2:3", embedded=[1, 0])


def test_database_backup_recovery_without_changing_identity(tmp_path):
    path = tmp_path / "eva.db"
    store = Store(path)
    original = store.identity()
    store.episode("test", "persistent episode")
    store.backup()
    store.close()
    path.write_bytes(b"not a SQLite database anymore")
    recovered = Store(path)
    try:
        assert recovered.identity() == original
        assert recovered.rows("episodes", kind="recovery")
        assert recovered.rows("episodes", kind="test")
        assert list(tmp_path.glob("eva.db.damaged-*"))
    finally:
        recovered.close()
