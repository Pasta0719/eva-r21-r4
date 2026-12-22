"""Portable receipt write/read tests; no actual root or WSL role in these fixtures."""
import os
from dataclasses import replace
from pathlib import Path

import pytest
from eva.kernel import canonical, digest
from matched_cold_control import DOMAIN
from matched_research_projection import Anchor, METRIC, protected_record
import matched_research_retention as retention


def test_retention_does_not_promote_a_measured_tie(tmp_path):
    coord = digest("comparison")
    owner = "aab33b44-663e-42cb-8376-796c47eb6285"
    event = "a02ce842-f368-43db-ae2a-12b34f5947b6"
    candidate = "7784efc4-ef33-48fa-85cd-187d255a920f"
    anchor = Anchor(coord, digest("proof"), owner, digest("before"), 2,
                    digest("after"), 3, digest("sqlite"), digest("method"),
                    digest("scope"), "cognition-session:" + digest("session"),
                    event, digest("experience"), candidate)
    result = dict(scope=DOMAIN, metric=METRIC, status="matched_blind_tie",
                  adoption_allowed=False, task_choice_compared=False, cpu_rss_matched=False)
    record = protected_record(anchor, result)
    raw = canonical(record).encode()
    fd = os.open(tmp_path, os.O_DIRECTORY | os.O_RDONLY)
    try:
        lease = iter((True, False))
        with pytest.raises(PermissionError, match="lease_lost_during_retention"):
            retention._append(fd, coord, raw, live=lambda: next(lease))
        assert list(tmp_path.iterdir()) == []
        retention._append(fd, coord, raw, live=lambda: True)
        path = tmp_path / retention._name(coord)
        assert path.read_bytes() == raw
        with pytest.raises(PermissionError, match="already_recorded"):
            retention._append(fd, coord, raw, live=lambda: True)
        conflict = protected_record(anchor, {**result, "status": "inconclusive"})
        with pytest.raises(PermissionError, match="retention_conflict"):
            retention._append(fd, coord, canonical(conflict).encode(), live=lambda: True)
        assert list(tmp_path.iterdir()) == [path]
        # Readback test covers the transport below the root dir gate.
        echoed = retention._check_record(path.read_bytes(), coord)
        kwargs = dict(expected=anchor, authenticated_sha256=digest(record), live=lambda _: True)
        assert retention.project_for_research(echoed, **kwargs) == {
            "kind": "matched_research_comparison", **result}
        with pytest.raises(PermissionError, match="unbound"):
            retention.project_for_research(echoed, **{**kwargs, "expected": replace(anchor, event=candidate)})
        with pytest.raises(PermissionError, match="bad_record"):
            retention._check_record(raw + b"\n", coord)
        with pytest.raises(PermissionError, match="bad_record"):
            retention._check_record(raw, digest("wrong request"))
        assert path.read_bytes() == raw and path.stat().st_nlink == 1
        assert path.stat().st_mode & 0o077 == 0
        fresh = digest("safe separate request")
        fresh_raw = canonical(protected_record(replace(anchor, request_sha256=fresh), result)).encode()
        lease = iter((True, True, False))
        with pytest.raises(PermissionError, match="lease_lost_after_retention"):
            retention._append(fd, fresh, fresh_raw, live=lambda: next(lease))
        assert (tmp_path / retention._name(fresh)).read_bytes() == fresh_raw
        # Simulate a crash between link creation and staging unlink.
        leftover = tmp_path / ".crash"
        os.link(path, leftover)
        with pytest.raises(PermissionError, match="retention_interrupted"):
            retention._append(fd, coord, raw, live=lambda: True)
        assert leftover.stat().st_nlink == 2
    finally:
        os.close(fd)


def test_user_cannot_open_supervisor_receipt_store(tmp_path):
    if os.geteuid() == 0:
        pytest.skip("requires a disposable non-root process")
    with pytest.raises(PermissionError, match="requires_supervisor"):
        retention._state_fd(Path(tmp_path))


def test_c_projection_capsule_rejects_raw_or_different_comparison():
    from hashlib import sha256
    from matched_later_dispatch import ClosedResearchComparison
    from research_c_launch import _payload

    anchor = Anchor(digest("request"), digest("proof"), "aab33b44-663e-42cb-8376-796c47eb6285",
                    digest("parent"), 2, digest("child"), 3, digest("sqlite"), digest("method"),
                    digest("scope"), "cognition-session:" + digest("session"),
                    "a02ce842-f368-43db-ae2a-12b34f5947b6", digest("experience"),
                    "7784efc4-ef33-48fa-85cd-187d255a920f")
    result = dict(scope=DOMAIN, metric=METRIC, status="matched_blind_tie",
                  adoption_allowed=False, task_choice_compared=False, cpu_rss_matched=False)
    original = protected_record(anchor,result)
    closed = ClosedResearchComparison(anchor,digest(original),result["status"])
    view = retention.project_for_research(original,expected=anchor,authenticated_sha256=closed.authenticated_sha256,
                                          live=lambda _:True)
    raw, sha = _payload(closed,view)
    assert sha256(raw).hexdigest() == sha
    assert retention._data_json(raw)["view"] == view
    for invalid in (original,{**view,"blind_labels":[]},{**view,"status":"matched_blind_accuracy_gain"}):
        with pytest.raises(PermissionError,match="invalid_c_capsule"):
            _payload(closed,invalid)
