"""Novelty layer A: presentation allocation, untrodden map, 3-stage.

Steering only: return conditions and the independent evaluation
criteria are unchanged, single with a reason still passes, and no
conclusion is handed over.  Old-generation parts (2 and 5) are
never presented as cumulative proof.
"""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "work", "EVA"))
from eva.cognition import learning_flow as lf
from eva.cognition import session_prompt
from eva.cognition.criterion_general import chain_from_wording
from test_composite_real import FakeStore


def _skill(description, generation=None, task="docs"):
    skill = {"task": task, "input_type": "texts",
             "output_type": "texts", "description": description}
    if generation is not None:
        skill["generation_acquired"] = generation
    return skill


# Many owned acts: known x known pairs are plentiful and writable,
# so without an allocation they would fill the presented head.
MANY_KNOWN = {
    "s1": _skill("不足情報の特定", 2),
    "s2": _skill("資料間の条件一致・分岐の列挙", 5),
    "s3": _skill("資料間の矛盾の特定", 3),
    "s4": _skill("根拠付き事実の列挙", 4),
    "s5": _skill("資料の要約（事実の網羅と根拠）", 6),
    "s6": _skill("条件を満たす対象の抽出と順序付け", 6),
    "s7": _skill("不足情報の特定→資料間の条件一致・分岐の列挙 [docs]", 7),
}


def test_head_allocation_new_acts_at_least_two_known_at_most_one():
    head = lf.composite_candidates(
        FakeStore(skills=dict(MANY_KNOWN)), limit=3)
    assert len(head) == 3
    new = [c for c in head if c["includes_unacquired_act"]]
    known = [c for c in head if not c["includes_unacquired_act"]]
    assert len(new) >= 2
    assert len(known) <= 1
    # New-act candidates head the presentation.
    assert head[0]["includes_unacquired_act"]


def test_candidates_are_writable_and_form_unique():
    skills = dict(MANY_KNOWN)
    # A second skill performing the same act: same forms through
    # another part id are one choice, presented once.
    skills["s1b"] = _skill("不足情報の特定", 8)
    candidates = lf.composite_candidates(
        FakeStore(skills=skills), limit=80)
    assert candidates
    forms = [tuple(c["form_acts"]) for c in candidates]
    assert len(forms) == len(set(forms))
    for candidate in candidates:
        # Every presented form is one acceptance accepts: no
        # adjacent identical acts, type mismatch or degenerate
        # chain is presented as choosable.
        acts, error = chain_from_wording(candidate["criterion_form"])
        assert error is None and acts == candidate["form_acts"]
        assert all(a != b for a, b in zip(acts, acts[1:]))


def test_draft_default_is_new_act_candidate():
    head = lf.composite_candidates(
        FakeStore(skills=dict(MANY_KNOWN)), limit=3)
    draft = lf.composite_draft(head)
    assert draft["composite_candidate"]["includes_unacquired_act"]
    # Even when a known x known candidate is listed first.
    known_first = sorted(
        head, key=lambda c: c["includes_unacquired_act"])
    draft = lf.composite_draft(known_first)
    assert draft["composite_candidate"]["includes_unacquired_act"]
    acceptance = session_prompt.criterion_acceptance(
        draft["learning_task"])
    assert acceptance["status"] == "criterion_triple_authorized"


def test_three_stage_part_presented_in_head_with_part_id():
    store = FakeStore(skills=dict(MANY_KNOWN))
    head = lf.composite_candidates(store, limit=3)
    three = [c for c in head if c["stages"] == 3]
    assert three
    candidate = three[0]
    # The generation-7 two-stage skill whole as the part, plus one
    # not-yet-owned act; the part id and form are named.
    assert candidate["part_skill_id"] == "s7"
    assert candidate["part_generation"] == 7
    assert candidate["part_form"] == \
        "不足情報の特定→資料間の条件一致・分岐の列挙"
    assert candidate["skill_ids"] == ["s7"]
    assert candidate["includes_unacquired_act"]
    assert candidate["form_acts"][:2] == ["missing", "compare"] or \
        candidate["form_acts"][1:] == ["missing", "compare"]
    # Its draft names the part id and binds as that part.
    draft = lf.composite_draft([candidate])
    assert draft["learning_task"]["part_skill_ids"] == ["s7"]
    assert "3段" in draft["learning_task"]["operation"]
    parts = lf.proposal_parts(store, draft["learning_task"])
    assert parts["bound"] is True
    assert parts["part_skill_ids"] == ["s7"]
    acceptance = session_prompt.criterion_acceptance(
        draft["learning_task"])
    assert acceptance["status"] == "criterion_triple_authorized"
    assert lf.single_skill_covered(
        store, draft["learning_task"], acceptance) is None


def test_old_or_unrecorded_generation_not_three_stage_part():
    skills = {
        "s1": _skill("不足情報の特定", 2),
        "s2": _skill("資料間の条件一致・分岐の列挙", 5),
        # Two-stage form, but generation 5 / unrecorded: not
        # presented as a cumulative three-stage part with a new
        # act.  Since the candidate-entrance repair they may be
        # presented in the known x known slot (certified part +
        # known act), which claims no cumulative proof; the old
        # part keeps the old-known reason burden.
        "old": _skill(
            "不足情報の特定→資料間の条件一致・分岐の列挙 [docs]", 5),
        "unknown": _skill(
            "資料間の矛盾の特定→根拠付き事実の列挙 [docs]"),
    }
    candidates = lf.composite_candidates(
        FakeStore(skills=skills), limit=80)
    three_stage_new = [
        c for c in candidates if c["stages"] == 3
        and c["includes_unacquired_act"]
        and set(c["skill_ids"]) & {"old", "unknown"}]
    assert not three_stage_new
    known = [c for c in candidates if c.get("known_act")
             and set(c["skill_ids"]) & {"old", "unknown"}]
    assert known
    assert all(c["reason_burden"] == "old_known_combination"
               for c in known if c["skill_ids"] == ["old"])


def test_part_id_must_match_whole_form_in_chain():
    store = FakeStore(skills=dict(MANY_KNOWN))
    # Naming the two-stage skill for a chain containing only its
    # first act binds nothing: the adopted skill is not what the
    # chain performs.
    task = {"dataset": "docs", "operation": "組み合わせる",
            "criterion": "不足情報の特定→根拠付き事実の列挙",
            "input_type": "texts", "output_type": "texts",
            "part_skill_ids": ["s7"]}
    parts = lf.proposal_parts(store, task)
    assert parts["bound"] is False
    assert parts["part_skill_ids"] == []
    # Naming the single-act part that does match binds that id
    # only, not every skill whose act appears.
    task["part_skill_ids"] = ["s1"]
    parts = lf.proposal_parts(store, task)
    assert parts["bound"] is True
    assert parts["part_skill_ids"] == ["s1"]
    # A non-inherited id binds nothing.
    task["part_skill_ids"] = ["nope"]
    assert lf.proposal_parts(store, task)["bound"] is False


def test_owned_acts_include_second_stage():
    # Only the two-stage skill is inherited: its second act is
    # owned, not presented as a not-yet-owned act.
    skills = {"s7": _skill(
        "不足情報の特定→資料間の条件一致・分岐の列挙 [docs]", 7)}
    store = FakeStore(skills=skills)
    candidates = lf.composite_candidates(store, limit=80)
    assert candidates
    assert all(c.get("new_act") not in ("missing", "compare")
               for c in candidates)
    assert all(c["stages"] == 3 for c in candidates)
    guide_map = lf.untrodden_map(store)
    assert {e["act"] for e in guide_map["owned_acts"]} == \
        {"missing", "compare"}
    assert "compare" not in {
        e["act"] for e in guide_map["unacquired_acts"]}


def test_untrodden_map_unranked_with_free_naming_field():
    sessions = [{"id": "x", "kind": "cognition_session",
                 "state": "ready", "journal": [
                     {"kind": "learning_preparation",
                      "task": {"criterion":
                               "不足情報の特定→資料間の矛盾の特定",
                               "input_type": "texts",
                               "output_type": "texts"}},
                     {"kind": "no_progress",
                      "status": "already_covered_by_inherited_skill",
                      "form_acts": ["missing", "compare"]}]}]
    store = FakeStore(skills=dict(MANY_KNOWN), sessions=sessions)
    guide_map = lf.untrodden_map(store)
    assert {e["act"] for e in guide_map["owned_acts"]} >= \
        {"missing", "compare", "contradict"}
    assert guide_map["unacquired_acts"]
    assert not ({e["act"] for e in guide_map["owned_acts"]}
                & {e["act"] for e in guide_map["unacquired_acts"]})
    assert guide_map["tried_forms"][0]["form"] == \
        "不足情報の特定→資料間の矛盾の特定"
    assert guide_map["failed_forms"][0]["form"] == \
        "不足情報の特定→資料間の条件一致・分岐の列挙"
    # Explicit free-naming field: the catalogue is not a ceiling.
    assert guide_map["self_named_act"] == ""
    assert "目録にない行為を自分で名指ししてよい" in guide_map["note"]
    assert "順位付け" in guide_map["note"]
    # The guide shown where the task is written says the same.
    guide = lf.composite_guide(
        lf.composite_candidates(store, limit=3))
    assert "untrodden_map" in guide
    assert "目録にない行為を自分で名指しして" in guide
    assert "最低2件" in guide and "最大1件" in guide


def test_map_wired_into_session_packet_fields():
    from eva.cognition import session

    class App:
        store = FakeStore(skills=dict(MANY_KNOWN))

    value = session._untrodden_map(App())
    assert value["owned_acts"] and value["self_named_act"] == ""
    # Budget packing may drop the map, but only just before the
    # candidates themselves.
    fields = session._DROPPABLE_PACKET_FIELDS
    assert fields.index("untrodden_map") < \
        fields.index("composite_candidates")
