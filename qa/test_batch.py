import json,runpy,subprocess
from pathlib import Path
from types import SimpleNamespace

def test_supervised_daily_cold_cycles(tmp_path,monkeypatch):
    root=Path(__file__).resolve().parents[1]
    mod=runpy.run_path(str(root/"Run-Growth.py"))
    cycle=mod["cycle"]
    for name in ("training","profile","verdicts"):(tmp_path/name).mkdir()
    config=dict(training_pin="1"*64,verdict_pin="2"*64,seconds=2)
    cfg=tmp_path/"mode.json"
    cfg.write_text(json.dumps(dict(mode="C",qwen="q",glimmer="g",context=16384,tokens=[6144,6144])))
    script="""
import runpy,httpx,sys
from pathlib import Path
from eva.daily import Daily
from eva.intelligence import daily_models as dm
dm.CONFIG=Path(sys.argv.pop(1))
configure=Daily.configure
def fixture(self,app):
    configure(self,app)
    app.registry.transports[dm.KEY]=httpx.MockTransport(lambda req:httpx.Response(200,json={"data":[{"id":"q"},{"id":"g"}]}) if req.method=="GET" else httpx.Response(503))
Daily.configure=fixture
runpy.run_module("eva",run_name="__main__")
"""
    def spawn(cmd,**kw):
        assert cmd[4:6]==["-m","eva"]
        return subprocess.Popen([cmd[0],"-S","-B","-c",script,str(cfg),*cmd[6:]],**kw)
    cycle.__globals__["subprocess"]=SimpleNamespace(Popen=spawn,STDOUT=subprocess.STDOUT)
    for i in range(2):
        try:metrics=cycle(tmp_path,config,i)
        except Exception:
            print((tmp_path/"process.log").read_text(errors="replace")[-1500:])
            raise
        assert metrics["skills"]==0
        state=mod["read"](tmp_path/"profile/daily-status.json")
        if not i:identity=state["identity"]
        assert state["identity"]==identity and state["stage"]=="stopped"
    rows=[json.loads(s) for s in (tmp_path/"events.jsonl").read_text(encoding="utf8").splitlines()]
    assert len([r for r in rows if r["kind"]=="growth"])==2

def test_status_loss_does_not_hang(tmp_path):
    import pytest
    (tmp_path/"profile").mkdir()
    cycle=runpy.run_path(str(Path(__file__).resolve().parents[1]/"Run-Growth.py"))["cycle"]
    g=cycle.__globals__
    states=iter([dict(pid=8,stage="running",instance="observed"),{},{}])
    g["read"]=lambda *a:next(states)
    g["subprocess"]=SimpleNamespace(STDOUT=None,Popen=lambda *a,**kw:SimpleNamespace(pid=8,poll=lambda:None))
    clock=iter([1,2,5,5,6,400,400])
    g["time"]=SimpleNamespace(monotonic=lambda:next(clock),sleep=lambda t:None,time=lambda:0)
    with pytest.raises(RuntimeError,match="not_confirmed_stopped"):
        cycle(tmp_path,dict(training_pin="1"*64,verdict_pin="2"*64,seconds=3),1)
    assert json.loads((tmp_path/"profile/daily-stop.json").read_text())=={"instance":"observed"}
