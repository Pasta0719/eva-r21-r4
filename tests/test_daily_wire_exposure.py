import asyncio
import sqlite3

import httpx
import pytest

from eva.cognition import daily_wire_exposure as exposure


def test_no_empty_legacy_inventory_and_cold_resume(tmp_path):
    path = tmp_path / "wire.db"
    assert exposure.WireExposure(path, "id").snapshot([], set()) is None
    assert not path.exists()
    wire = exposure.WireExposure(path, "id", fresh=True)
    assert wire.snapshot([], set()) is None
    asyncio.run(wire.before_request(httpx.Request("POST", "http://local",
                json={"messages": [{"content": " FoO-8 "}]})))
    assert wire.rejects(["foo-8"]) and not wire.rejects(["foo-9"])
    signature = wire.snapshot([], set())["head"]
    wire.close()
    assert exposure.WireExposure(path, "another").snapshot([], set()) is None
    resumed = exposure.WireExposure(path, "id")
    assert resumed.rejects([" foo-8 "])
    assert resumed.snapshot([], set())["head"] == signature
    resumed.close()
    assert b"FoO-8" not in path.read_bytes()


@pytest.mark.parametrize("case", ["attachment", "capacity", "malformed"])
def test_capture_gaps_cannot_be_cleared_by_more_work(tmp_path, monkeypatch, case):
    path = tmp_path / "wire.db"
    wire = exposure.WireExposure(path, "id", fresh=True)
    if case == "attachment":
        data = {"json": {"image_url": "https://local.invalid/image"}}
    elif case == "capacity":
        monkeypatch.setattr(exposure, "MAX_TOKENS", 1)
        data = {"json": {"text": "example"}}
    else:
        data = {"content": b"not-json"}
    asyncio.run(wire.before_request(httpx.Request("POST", "http://local", **data)))
    wire.close()
    new = exposure.WireExposure(path, "id")
    asyncio.run(new.before_request(httpx.Request("POST", "http://local", json={"input": "new"})))
    with pytest.raises(ValueError, match="inventory_incomplete"):
        new.rejects(["new"])
    new.close()
    with sqlite3.connect(path) as db:
        assert db.execute("SELECT calls, incomplete FROM coverage").fetchone() == (0, 1)
        assert not db.execute("SELECT id FROM tokens").fetchall()
