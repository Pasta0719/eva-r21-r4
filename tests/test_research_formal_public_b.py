import json
from uuid import uuid4

from research_formal_b_author import assemble_public_b


def test_prebirth_b_descriptors_verify_for_both_public_families():
    result=assemble_public_b(str(uuid4()),reviewed_a=(),still_independent=lambda:True)
    assert len(result)==4
    assert sum(len(json.loads(x)["inputs"]) for name,x in result.items() if not name.endswith(".sources.json"))==8
