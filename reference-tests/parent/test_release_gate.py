import json
from pathlib import Path

from audit.release_gate import build_id, check_live, verify


def test_release_gate_rejects_incomplete_and_wrong_build(tmp_path):
    source = Path(__file__).resolve().parents[1]
    blocked = tmp_path/"ledger.json"
    blocked.write_text(json.dumps({"build_id":"0"*64,"gates":{"A":{"status":"pass","build_id":"0"*64}}}))
    result=verify(source,blocked)
    assert result["status"]=="not_ready"
    assert set(result["blocked"]) == set("ABCDEFGHIJ")|{"windows","build"}
    assert result["build_id"]==build_id(source)


def test_short_or_wrong_scope_soak_is_not_live_acceptance(tmp_path):
    p=tmp_path/"run.jsonl"
    b="6"*64
    def write(mode,secs,build):
        rows=[
            {"kind":"start","mode":mode,"model":"local-fixture","build_id":build,"at":"2026-01-01T00:00:00+00:00"},
            {"kind":"sample","seconds":2,"at":"2026-01-01T00:00:02+00:00"},
            {"kind":"end","build_id":build,"seconds":secs,"at":"2026-01-01T00:00:04+00:00"}]
        p.write_text("\n".join(json.dumps(x) for x in rows))
    write("simulated",3602,b)
    assert check_live(p,b)=="no real model run"
    write("isolated_loopback_model",4,"other")
    assert check_live(p,b)=="continuous run is for a different or unspecified build"
    write("isolated_loopback_model",4,b)
    assert check_live(p,b)=="not 60 continuous minutes"
