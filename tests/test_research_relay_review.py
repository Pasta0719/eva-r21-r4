import pytest

from research_relay_review import review
from research_wire_trace import RelayTrace

A = ("POST", "/v1/chat/completions", b"sent prompt", "completed")
B = ("GET", "/v1/models", None, "possibly_forwarded")


@pytest.mark.parametrize("fault",[None,"changed","incomplete","revoked","rejected","detail"])
def test_review_requires_exact_closed_replay_and_private_comparison(fault):
    trace = RelayTrace(maximum=2)
    for record in (A,B):
        trace.opened(*record[:3])
        trace.ended(record[3])
    trace.terminal("founder_evidence_ready")
    proof = trace.receipt()
    supplied = (A,B)
    if fault == "changed":
        supplied = (A,(*B[:3],"completed"))
    if fault == "incomplete":
        supplied = (A,)
    seen = []
    def compare(*frame):
        seen.append(frame)
        if fault == "detail":
            raise ValueError("private evaluator data")
        return fault != "rejected"
    def stopped():
        return not (fault == "revoked" and seen)
    args = dict(expected=proof,maximum=2,still_stopped=stopped,review_visible=compare)
    if fault is None:
        assert review(supplied,**args)==proof["relay_sha256"]
        assert seen==[A[:3],B[:3]]
    else:
        with pytest.raises(PermissionError,match="^preview_founder_protected_wire_review_unproved$") as error:
            review(supplied,**args)
        assert error.value.__context__ is None
        if fault in ("changed","incomplete"):
            assert not seen


def test_host_memory_capture_matches_exact_replay_without_changing_receipt():
    trace=RelayTrace(maximum=2,custody_bytes=1024)
    for row in (A,B):
        trace.opened(*row[:3])
        trace.ended(row[3])
    with pytest.raises(PermissionError,match="trace_not_closed"):
        trace.take_custody_records()
    trace.terminal("founder_evidence_ready")
    proof=trace.receipt()
    raw=trace.take_custody_records()
    assert raw==(A,B)
    with pytest.raises(PermissionError,match="custody_unavailable"):
        trace.take_custody_records()
    assert proof==trace.receipt()
    assert review(raw,expected=proof,maximum=2,still_stopped=lambda:True,
                  review_visible=lambda *args:True)==proof["relay_sha256"]


def test_host_memory_capture_will_not_review_a_truncated_snapshot():
    trace=RelayTrace(maximum=2,custody_bytes=512)
    trace.opened(*A[:3])
    trace.ended(A[3])
    with pytest.raises(PermissionError,match="custody_bound"):
        trace.opened(*B[:3])
    trace.terminal("founder_evidence_ready")
    with pytest.raises(PermissionError,match="trace_not_closed"):
        trace.take_custody_records()


def test_review_does_not_return_a_digest_changed_by_custody_callback():
    trace=RelayTrace(maximum=1)
    trace.opened(*A[:3])
    trace.ended(A[3])
    trace.terminal("founder_evidence_ready")
    expected=trace.receipt()
    def alter(*args):
        expected["relay_sha256"]="a"*64
        return True
    with pytest.raises(PermissionError,match="wire_review_unproved"):
        review((A,),expected=expected,maximum=1,still_stopped=lambda:True,review_visible=alter)
