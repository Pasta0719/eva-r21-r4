"""Run offscreen against a DB produced by the historical writer, without mutating it."""
import asyncio
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from eva.app import EVA
from eva.cognition.advancement import register_progress
from eva.kernel import CognitiveEvent, canonical
from eva.interest_record import normalize_interest


def test_interest_write_contract_and_unknown_vs_measured_zero(tmp_path):
    async def run():
        app=EVA(tmp_path/"eva.db",tmp_path/"scratch")
        try:
            unmeasured=app.workspace.knowledge.concept("評価待ち")
            zero=app.workspace.knowledge.concept("証跡なし")
            old=app.workspace.knowledge.concept("以前の資料")
            row={"concept_ids":[old],"strength":.5,"uncertainty":.27,"learning_progress":0.9}
            with app.store.transaction():
                app.store.db.execute("INSERT INTO interests VALUES (?,?,?)",(old,canonical(row),"2026-12-01"))
            parsed=app.store.get("interests",old)
            assert parsed["uncertainty"] == .27 and parsed["uncertainty_status"]=="legacy_record"
            assert parsed["learning_progress"] is None and parsed["learning_status"]=="not_measured"
            assert json.loads(app.store.db.execute("SELECT body FROM interests WHERE id=?",(old,)).fetchone()[0])==row
            register_progress(app.store,{"concept_ids":[unmeasured],"proposed_activity":"research"},{"error":"unavailable"})
            fail=app.store.get("interests",unmeasured)
            assert fail["uncertainty"] is None and fail["uncertainty_status"]=="not_measured"
            assert fail["learning_progress"] is None and fail["learning_last_attempt_status"]=="failed"
            register_progress(app.store,{"concept_ids":[zero],"proposed_activity":"learn"},{})
            scored=app.store.get("interests",zero)
            assert scored["uncertainty"] is None
            assert scored["learning_status"]=="measured" and scored["last_measured_progress"]==0
            event=CognitiveEvent("test","dialogue",{"text":"感度の試験"},uncertainty=.42).record()
            app.workspace._interest(event,[zero],app.store.get("emotion_states","current"))
            checked=app.store.get("interests",zero)
            assert checked["uncertainty"]==.42 and checked["uncertainty_status"]=="event_estimate"
            assert checked["uncertainty_event_id"]==event["id"] and checked["last_measured_progress"]==0
            # Writing a legacy/malformed shape cannot introduce false measured values.
            app.store.put("interests","old-fault",{"uncertainty":True,"learning_status":"measured",
                        "learning_progress":"0.2", "stagnation_score":-1,"method_attempts":None})
            malformed=app.store.get("interests","old-fault")
            assert malformed["uncertainty"] is None and malformed["stagnation_score"] is None
            assert malformed["learning_progress"] is None and malformed["method_attempts"]=={}
            assert normalize_interest("old-fault",malformed)==malformed
        finally:
            await app.close()
    asyncio.run(run())


def _historical_db(path, baseline):
    code="""
import sys
from pathlib import Path
from eva.app import EVA
from eva.cognition.advancement import register_progress
app=EVA(Path(sys.argv[1]),Path(sys.argv[2]))
app.configure(background_enabled=False)
key=app.workspace.knowledge.concept('旧版で作った関心')
register_progress(app.store, {'concept_ids':[key],'proposed_activity':'research'}, {})
raw=app.store.db.execute("SELECT body FROM interests WHERE id=?",(key,)).fetchone()[0]
assert 'uncertainty' not in raw
print(key)
app.store.close()
"""
    return subprocess.check_output([sys.executable,"-B","-c",code,str(path),str(path.parent/"old-scratch")],
                                   cwd=baseline,text=True).strip().splitlines()[-1]


def test_historical_interest_actual_qt_boot_and_continuous_refresh(tmp_path):
    from PySide6.QtCore import QTimer
    from PySide6.QtWidgets import QApplication
    from eva.gui import Window
    baseline=Path(os.environ.get("EVA_115_BASELINE","/tmp/eva115baseline"))
    if not baseline.is_dir():
        pytest.skip("exact 1.1.5 package required")
    db=tmp_path/"eva.db"
    legacy_id=_historical_db(db,baseline)
    qt=QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    win=Window(db,tmp_path/"scratch")
    fail=[]
    samples=[]
    def start(_):
        try:
            interest=win.tables["interests"]
            assert interest.updatesEnabled()
            assert interest.item(0,2).text()=="未測定"
            assert interest.item(0,3).text() in ("0","0.0")
            # Exercise every table projection against a sparse legacy row.
            for table in win.tables.values():
                table.fill([("malformed", None), ("sparse", {"name":"旧版"})])
                assert table.rowCount()==1 and table.updatesEnabled()
            real=win._paint
            # Simulate a non-cell painting exception after rendering has already begun.
            injected={"done":False}
            def paint(data):
                real(data)
                if not injected["done"]:
                    injected["done"]=True
                    raise RuntimeError("test render interruption")
            win._paint=paint
            win._refresh()
        except Exception as error:
            fail.append(error)
            win._quit()
    def verify(name, data):
        if name!="snapshot":
            return
        samples.append((win.refreshing, win._paint_error_signature))
        if len(samples)==1:
            QTimer.singleShot(0,win._refresh)
        elif len(samples)==2:
            try:
                assert win.tables["interests"].item(0,2).text()=="未測定"
                assert all(t.updatesEnabled() for t in win.tables.values())
            except Exception as error:
                fail.append(error)
            win._quit()
    win.bridge.ready.connect(start)
    win.bridge.result.connect(verify)
    timer=QTimer()
    timer.setSingleShot(True)
    timer.timeout.connect(win._quit)
    timer.start(20000)
    win.show()
    qt.exec()
    timer.stop()
    win.bridge.thread.join(8)
    assert not win.bridge.thread.is_alive()
    assert not fail and len(samples)>=2, (fail,samples)
    assert samples[0][0] is False and samples[0][1] is not None
    assert samples[1] == (False,None)
    # No rewrite of the original historical row occurred during GUI display.
    with sqlite3.connect(db) as check:
        row=check.execute("SELECT body FROM interests WHERE id=?",(legacy_id,)).fetchone()
        assert "uncertainty" not in json.loads(row[0])


def test_table_recovers_signals_and_same_snapshot_after_partial_draw(monkeypatch):
    from PySide6.QtWidgets import QApplication
    from eva.gui import DetailTable
    qt=QApplication.instance() or QApplication([])
    table=DetailTable(["A","B"],["name","score"])
    rows=[("one",{"name":"既存","score":0.0})]
    original=table.setItem
    def broken(row,col,item):
        if col==1:
            raise RuntimeError("partial draw fixture")
        original(row,col,item)
    monkeypatch.setattr(table,"setItem",broken)
    with pytest.raises(RuntimeError,match="partial draw"):
        table.fill(rows)
    assert table.updatesEnabled() and not table.signalsBlocked() and table.cache is None
    monkeypatch.setattr(table,"setItem",original)
    table.fill(rows)
    assert table.item(0,0).text()=="既存" and table.item(0,1).text()=="0.0"
    assert table.updatesEnabled() and not table.signalsBlocked()
