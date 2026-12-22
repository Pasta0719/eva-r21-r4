import pytest

from eva.dsl import node
from eva.learning import research_submission as subject


def test_two_different_typed_shapes_use_one_grammar():
    nums=node("const","nums",value=[-11,22,-35])
    norm=node("map","nums",nums,node("abs","num",node("item","num")))
    reading=node("median","num",norm)
    text=node("const","text",value="a name which is never exported")
    terms=node("split","texts",text)
    normalized=node("map","texts",terms,node("lower","text",node("item","text")))
    count=node("list_len","num",normalized)
    plans=[]
    for ast in (reading,count):
        program={"input_type":"bool","output_type":ast["type"],"ast":ast}
        plan=subject.from_cases([(1,program,["S1.operand"],[])])
        assert plan is not None
        assert "a name" not in str(plan) and "35" not in str(plan)
        assert subject.from_cases([(1,program,["S1.operand","S1.aux"],[])]) is None
        assert subject.from_cases([(1,program,["S1.operand"],["stored-skill"])]) is None
        plans.append(plan)
    assert [(p["input_type"],p["output_type"]) for p in plans] == [("nums","num"),("text","num")]


@pytest.mark.parametrize("wire", ["\ud800", "a"*4097, "["*1300+"]"*1300, '{"format": "ambiguous"}'])
def test_malformed_or_oversized_proposals_rejected(wire):
    with pytest.raises(ValueError):
        subject.decode(wire)
