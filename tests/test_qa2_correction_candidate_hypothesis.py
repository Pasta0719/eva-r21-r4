"""QA2 slice: dialogue correction, candidate presentation, growth
hypotheses.

- A correction in a phrasing no list contains confirms through
  EVA's judgement quoting the owner's recorded words verbatim;
  an invented quote never confirms.  Contradictory corrections
  on one topic resolve to the newest owner statement, with the
  older kept as superseded history.
- A skill's form is read from its executable pipeline, not its
  description wording, so a renamed skill's acts are owned acts
  and its form is returned at proposal time.  Behavioural
  knownness enumerates every type-compatible pair, not twelve.
- A growth hypothesis registers as a learning-method candidate,
  is trialled under the existing evidence thresholds, and its
  outcome (adopted/applied, retired, still trialling) reads back
  into EVA's next input.  Adoption criteria are unchanged.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))

from eva.cognition import design_findings, learning_flow as lf
from eva.dsl import node
from eva.learning.skill_precheck import chain_pairs
from eva.memory import (Knowledge, Store, confirm_correction_quote,
                        correction_from_dialogue,
                        owner_correction_records,
                        recent_owner_corrections)
from test_composite_real import FakeStore


def _store(tmp_path):
    return Store(tmp_path / "eva.db")


# --- 1. dialogue correction -------------------------------------------

def test_unlisted_phrasing_confirms_by_verbatim_quote(tmp_path):
    store = _store(tmp_path)
    Knowledge(store).record_owner_correction(
        "好きなのは青7", provenance={"turn_id": "t0"})
    # A phrasing the intake list does not contain.
    stated = "うーん、赤7の方がしっくり来るかな。好きなのは赤7でお願い"
    assert correction_from_dialogue(stated) is None
    store.episode("dialogue", stated, {"source": "dialogue"})
    key = confirm_correction_quote(
        store, "好きなのは赤7でお願い", topic="好きなの")
    assert key
    # Newest value for the topic is the only current one.
    assert recent_owner_corrections(store) == ["好きなのは赤7でお願い"]
    rows = store.rows("operational", 10, kind="owner_correction")
    statuses = {row["text"]: row["status"] for _k, row in rows}
    assert statuses["好きなのは青7"] == "superseded"
    assert statuses["好きなのは赤7でお願い"] == "confirmed"


def test_invented_quote_never_confirms(tmp_path):
    store = _store(tmp_path)
    store.episode("dialogue", "今日は暑いね", {"source": "dialogue"})
    assert confirm_correction_quote(
        store, "好きなのは赤7", topic="好きなの") is None
    assert recent_owner_corrections(store) == []


def test_weak_opener_alone_is_not_a_correction():
    assert correction_from_dialogue("実は昨日映画を見た") is None
    assert correction_from_dialogue("本当は眠い") is None
    # Strong acts and declarations still confirm at intake.
    assert correction_from_dialogue("AではなくBだよ")
    assert correction_from_dialogue("訂正：好きなのは赤7") == "好きなのは赤7"


def test_contradictory_corrections_latest_wins_and_flip_back(tmp_path):
    store = _store(tmp_path)
    knowledge = Knowledge(store)
    knowledge.record_owner_correction(
        "好きなのは赤7", provenance={"turn_id": "t1"})
    knowledge.record_owner_correction(
        "好きなのは青7", provenance={"turn_id": "t2"})
    knowledge.record_owner_correction(
        "明日は休み", provenance={"turn_id": "t3"})
    records = owner_correction_records(store)
    texts = [row["text"] for row in records]
    # One current value per topic; other topics coexist.
    assert "好きなのは青7" in texts
    assert "好きなのは赤7" not in texts
    assert "明日は休み" in texts
    # Stating the superseded value again makes it newest, not a
    # revival of the old record under its old timestamp.
    knowledge.record_owner_correction(
        "好きなのは赤7", provenance={"turn_id": "t4"})
    texts = [row["text"] for row in owner_correction_records(store)]
    assert "好きなのは赤7" in texts
    assert "好きなのは青7" not in texts
    rows = store.rows("operational", 10, kind="owner_correction")
    assert len(rows) == 4  # history kept, nothing deleted


def test_recent_owner_turns_reach_session_packet(tmp_path):
    store = _store(tmp_path)
    store.episode("dialogue", "好きなのは赤7でお願い",
                  {"source": "dialogue"})
    from eva.cognition import session
    turns = session._recent_owner_turns(
        type("App", (), {"store": store})())
    assert turns and turns[0]["text"] == "好きなのは赤7でお願い"
    assert "owner_correction" in session.CORRECTION_HINT


def test_explicit_replaces_supersedes_without_topic_match(tmp_path):
    store = _store(tmp_path)
    knowledge = Knowledge(store)
    knowledge.record_owner_correction(
        "集合は3時", provenance={"turn_id": "t1"})
    knowledge.record_owner_correction(
        "やっぱり4時にしよう", provenance={"turn_id": "t2"},
        replaces="集合は3時")
    assert recent_owner_corrections(store) == ["やっぱり4時にしよう"]


# --- 2. candidate presentation ----------------------------------------

def _program(op, source="texts", target="texts"):
    return {"input_type": source, "output_type": target,
            "ast": node(op, target, node("input", source))}


def _certified(skill):
    return {**skill,
            "certification": {"status": "certified",
                              "generation_counted": True}}


def test_renamed_skill_form_read_from_executable_pipeline():
    # Description wording names no canonical act; the executable
    # pipeline performs missing -> contradict.
    chain = {
        "input_type": "texts", "output_type": "texts",
        "ast": node("general_contradict", "texts",
                    node("general_missing", "texts",
                         node("input", "texts")))}
    skill = {"task": "docs", "input_type": "texts",
             "output_type": "texts",
             "description": "何が足りないか見つけて食い違いも拾うやつ",
             "executable_representation": chain,
             "generation_acquired": 8}
    acts, source = lf.skill_form(skill)
    assert acts == ["missing", "contradict"]
    assert source == "executable_pipeline"
    # The same form proposed again is returned, whatever the
    # skill is called.
    store = FakeStore(skills={"s1": _certified(skill)})
    covered = lf.same_form_covered(store, {
        "criterion": "不足情報の特定→資料間の矛盾の特定",
        "input_type": "texts", "output_type": "texts"})
    assert covered and covered["same_form"]
    # Its acts are owned, so presentation does not offer them as
    # not-yet-owned acts.
    skills = lf.inherited_skills(store)
    assert lf.owned_acts(skills) == {"missing", "contradict"}
    candidates = lf.composite_candidates(store, limit=12)
    for candidate in candidates:
        assert candidate.get("new_act") not in (
            "missing", "contradict")


def test_recorded_form_beats_description_wording():
    skill = {"task": "docs", "input_type": "texts",
             "output_type": "texts",
             "description": "資料の要約（事実の網羅と根拠）",
             "form_acts": ["missing"]}
    acts, source = lf.skill_form(skill)
    assert acts == ["missing"]
    assert source == "recorded_form"


def test_chain_pairs_enumerates_every_pair_not_twelve():
    skills = {f"s{i}": {"input_type": "texts",
                        "output_type": "texts"}
              for i in range(8)}
    pairs = chain_pairs(skills, "texts", "texts")
    assert len(pairs) == 8 * 7
    assert len(pairs) > 12
    # Type-incompatible pairs are the only ones excluded.
    skills["n1"] = {"input_type": "nums", "output_type": "num"}
    pairs = chain_pairs(skills, "texts", "texts")
    assert all("n1" not in pair for pair in pairs)


# --- 3. growth hypothesis verification exit ---------------------------

def _finding(store, hypothesis="候補を先に列挙してから不足を特定すると複合が増える"):
    row = {"id": "cognition-session:" + "b" * 64}
    return design_findings.archive_declared(store, row, {
        "target": "learning", "contrast": "候補提示の順序を変える",
        "prediction": "improves", "hypothesis": hypothesis,
        "next_action": "まず候補を列挙し、次に不足を特定して比べる"})


def test_hypothesis_registers_for_trial_and_returns_state(tmp_path):
    store = _store(tmp_path)
    key = _finding(store)
    assert key
    record = store.get("operational", key)
    assert record["apply_allowed"] is False
    verification = record["verification"]
    assert verification["route"] == "learning_method_trial"
    assert verification["status"] == "candidate_trialling"
    method_id = verification["method_id"]
    method = store.get(
        "operational", "proposed_learning_method:" + method_id)
    assert method and method["status"] == "candidate"
    # The state returns to EVA's next input.
    recent = design_findings.recent(store)
    assert recent[0]["verification_status"] == "candidate_trialling"
    assert recent[0]["verification_method_id"] == method_id
    # Re-archiving the same hypothesis is idempotent and does not
    # register a second candidate.
    assert _finding(store) == key
    summaries = design_findings.verify_pending(store)
    assert summaries[0]["status"] == "candidate_trialling"


def test_hypothesis_adopted_only_on_existing_evidence(tmp_path):
    store = _store(tmp_path)
    key = _finding(store)
    method_id = store.get("operational", key)["verification"]["method_id"]
    # Trial evidence below the existing thresholds: not adopted,
    # not applied, however the hypothesis reads.
    store.put("improvement_methods", "shape-a", {
        "strategy": method_id, "features": "texts>texts",
        "evaluation_results": [
            {"success": True, "holdout_score": 1.0,
             "prior_capabilities_preserved": True}]})
    summaries = design_findings.verify_pending(store)
    assert summaries[0]["status"] == "candidate_trialling"
    assert store.get("operational", key)["apply_allowed"] is False
    # Evidence meeting the existing rule (3 trials, 2 shapes,
    # quality >= 0.8, no-degradation recorded) adopts and applies.
    store.put("improvement_methods", "shape-a", {
        "strategy": method_id, "features": "texts>texts",
        "evaluation_results": [
            {"success": True, "holdout_score": 1.0,
             "prior_capabilities_preserved": True},
            {"success": True, "holdout_score": 0.9,
             "prior_capabilities_preserved": True}]})
    store.put("improvement_methods", "shape-b", {
        "strategy": method_id, "features": "text>texts",
        "evaluation_results": [
            {"success": True, "holdout_score": 0.9,
             "prior_capabilities_preserved": True}]})
    summaries = design_findings.verify_pending(store)
    assert summaries[0]["status"] == "adopted_applied"
    record = store.get("operational", key)
    assert record["apply_allowed"] is True
    assert record["verification"]["prediction_supported"] is True
    assert record["verification"]["evidence_trials"] == 3
    recent = design_findings.recent(store)
    assert recent[0]["verification_status"] == "adopted_applied"


def test_old_finding_without_verification_is_backfilled(tmp_path):
    store = _store(tmp_path)
    # A finding archived before the verification route existed.
    key = design_findings.PREFIX + "old"
    with store.local_experience():
        store.put("operational", key, {
            "kind": design_findings.KIND, "_local_experience": True,
            "target": "learning", "counterfactual": "順序を変える",
            "prediction": "improves",
            "hypothesis": "失敗例を集めてから候補を絞ると速い",
            "next_action": "失敗例を集めて比べる",
            "scope": "archived_not_applied_or_evaluated",
            "apply_allowed": False})
    summaries = design_findings.verify_pending(store)
    assert summaries[0]["status"] == "candidate_trialling"
    record = store.get("operational", key)
    assert record["verification"]["method_id"]
