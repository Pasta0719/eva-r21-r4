from pathlib import Path
import runpy,json,sys
from types import SimpleNamespace
import pytest

def test_launcher_plan(tmp_path,monkeypatch):
    main=runpy.run_path(str(Path(__file__).resolve().parents[1]/"Run-Local.py"))["main"]
    g=main.__globals__
    calls=[]
    g.update(root=tmp_path,models=lambda:{"q","g"},subprocess=SimpleNamespace(run=lambda cmd,**kw:calls.append(cmd)))
    (tmp_path/"daily-models.json").write_text(json.dumps(dict(mode="C",qwen="q",glimmer="g")))
    monkeypatch.setattr(sys,"argv",["Run-Local.py","all"])
    main()
    assert [c[-1] for c in calls]==["Compare-Daily.py","Run-Growth.py"]
    g["models"]=lambda:{"q"}
    with pytest.raises(SystemExit):main()
    assert len(calls)==2
    g["models"]=lambda:{"q","g"}
    sys.argv[1]="daily"
    main()
    main()
    paths=[Path(c[c.index("--data-dir")+1]) for c in calls[-2:]]
    assert len(set(paths))==2 and all(p.parent==tmp_path and p.is_dir() for p in paths)
