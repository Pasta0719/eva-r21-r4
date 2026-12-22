import json

import pytest

from continuation_lamq import UTILITY_FRAMES
from research_numeric_exposure import construct

_PRIVATE = ([109,-203,17], [331,59,-91])


def test_comparison_covers_observed_source_chat_and_utilities():
    with pytest.raises(PermissionError,match="source_unproved"):
        construct(protected_inputs=_PRIVATE, public_sources=(b"\n[-203, 17, 109]\n",))
    check=construct(protected_inputs=_PRIVATE, public_sources=(b"[17,109,-204]",))
    assert check("GET","/v1/models",None)
    chat=lambda body: check("POST","/v1/chat/completions",json.dumps(body).encode())
    assert chat({"messages":[{"role":"user","content":"Only public [17,109,-204]."}]})
    assert not chat({"messages":[{"role":"user","content":"Shown: [＋109.0, −203, 17]"}]})
    assert not chat({"messages":[{"role":"user","content":[{"value":[-91,331,59]}]}]})
    for path in UTILITY_FRAMES.values():
        assert not check("POST",path,b'{"text":"[59,331,-91]"}')
    assert not check("POST","/v1/chat/completions",b'{"messages":[],"messages":[]}')
    assert not check("POST","/v1/chat/completions",b'{"text":NaN}')
    assert not check("POST","/unknown",b'{}')


@pytest.mark.parametrize("rows", [(),([3,-4],[3,-4]),([0],[0,1]),([True,5],)])
def test_bad_or_duplicate_material_refused(rows):
    with pytest.raises(PermissionError,match="source_unproved"):
        construct(protected_inputs=rows, public_sources=(b"no rows",))


def test_nested_json_and_escaped_public_input_are_compared():
    escaped = br'{"body":"[109,-203,17]"}'
    with pytest.raises(PermissionError,match="source_unproved"):
        construct(protected_inputs=_PRIVATE, public_sources=(escaped,))
    check=construct(protected_inputs=_PRIVATE, public_sources=(b"unrelated",))
    framed=json.dumps({"messages":[{"content":escaped.decode()}]}).encode()
    assert not check("POST","/v1/chat/completions",framed)
    assert not check("POST","/v1/chat/completions",b'{"text":1e999}')
