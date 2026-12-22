import pytest

from eva.cognition.route_contract import available_additions, deliver, validate
from eva.cognition.topology import EDGES


def test_old_and_novel_routes_preserve_source_and_only_send_typed_values():
    assert validate(EDGES) == EDGES
    current = (("Curiosity", "Imagination"),)
    novel = (*current, ("Imagination", "Learning"))
    assert novel in list(available_additions(current))
    frame = {"Curiosity": {"open_gap": True}, "Imagination": {"analogy_available": False},
             "Learning": {"preparing": False}, "protected": {"always": True}}
    assert deliver(novel, frame) == {"Imagination": {"Curiosity": True},
                                     "Learning": {"Imagination": False}}
    assert frame["protected"]["always"] is True
    assert frame["Learning"] == {"preparing": False}


@pytest.mark.parametrize(("links","error"), [
    ([("Curiosity","Learning"),("Learning","Curiosity")],"advisory_cycle"),
    ([("Curiosity","Learning"),("Curiosity","Learning")],"duplicate_advisory_link"),
    ([("Criticism","Prediction")],"incompatible_advisory_link"),
    ([("Association","Tools")],"unknown_advisory_role"),
    ([("Association","Planning","criterion")],"invalid_route_shape"),
    ([{"source":"Curiosity","target":"Imagination"}],"invalid_route_shape"),
    ([("Reflection","Learning")]*13,"invalid_route_size"),
])
def test_rejects_incompatible_graph_and_privilege_targets(links,error):
    with pytest.raises(ValueError,match=error):
        validate(links)


def test_bad_value_is_not_delivered():
    with pytest.raises(ValueError,match="advisory_value_type_mismatch"):
        deliver([("Metacognition","Planning")],{"Metacognition":{"stagnation":"not a measurement"}})
