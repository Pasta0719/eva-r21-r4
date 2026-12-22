"""Read-only local archive history, including the real offscreen Window and Bridge."""
import asyncio
import json
import re
import threading

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QPushButton

from eva.app import EVA
from eva.dsl import node
from eva.evolution import archive_evidence, archive_inspection as inspection
from eva.gui import Bridge, Window
from eva.kernel import digest
from eva.learning import Task
from eva.memory import Store


def selected(row):
    return row[1]["selection"]


def lookup(page, name):
    return next(row for row in page["rows"] if row[1]["task"]==name)


async def real_historical(database, scratch):
    app = EVA(database,scratch)
    old = "catalog:bound-typed-archive"
    unbound = "catalog:old-wrapper-before-task-seal"
    training = [(f"training-{i}",len(f"training-{i}")) for i in range(5)]
    held = [(f"PRIVATE_OLD_ORACLE_CASE_{i}",len(f"PRIVATE_OLD_ORACLE_CASE_{i}")) for i in range(6)]
    frozen = Task(old,"private labels","text","num",training,held)
    expr = {"input_type":"text","output_type":"num","ast":node("text_len","num",node("input","text"))}
    eid,result = await app.evolution.lab.evaluate(expr,held,{},local_examples=True,
                                                   independent_replay=True,archive_task=old)
    assert result["passed"] and result["all_examples_matched"]
    app.evolution._archive("candidate-bound",frozen,expr,result,5,experiment=eid,skills={})
    old_eid,old_result = await app.evolution.lab.evaluate(expr,held,{},local_examples=True,independent_replay=True)
    assert old_result["passed"]
    oracle = archive_evidence._oracle(unbound,("text","num"),
                                      archive_evidence._indexed("text","num",old_result["inputs"],old_result["expected"]))
    # Genuine old isolated proof, but the historical wrapper did not bind the
    # task in the independent seal. Treat it like the former shipped format.
    app.store.put("archive","release-evidence-before-task-seal",{
        "task":unbound,"program":expr,"behavior":old_result["outputs"],"behavior_probe":{
        "version":archive_evidence.VERSION,"oracle":oracle,"program_hash":digest(expr),
        "experiment":old_eid,"experiment_hash":digest(old_result),"skill_context_hash":digest({}),"case_count":6}})
    app.store.put("archive","legacy-without-measured-probe",{
        "task":"catalog:display-only-old-release","program":expr,
        "behavior":["PRIVATE_LEGACY_VECTOR"],"behavioral_novelty":.99})
    return app, old, unbound, eid


def test_real_seal_and_prior_release_stay_distinct_with_unchanged_activity_and_database(tmp_path):
    async def go():
        app, bound, unbound, exp = await real_historical(tmp_path/"eva.db",tmp_path/"trusted_lab")
        try:
            values=[f"PRIVATE_CURRENT_DIFFERENT_DATA_{i}" for i in range(7)]
            newer=Task(bound,"replacement same task name","text","num",
                       [(f"other-{i}",len(f"other-{i}")) for i in range(4)],[(x,len(x)) for x in values])
            app.evolution.register_task(newer)
            original=app.store.db.serialize()
            old_identity=app.store.identity()
            statements=[]
            app.store.db.set_trace_callback(statements.append)
            first=inspection.page(app.store)
            assert first["scope"] == inspection.SCOPE and first["next_before"] is None
            assert len(statements)==1 and "FROM archive" in statements[0]
            assert lookup(first,bound)[1]["status"]=="verification_not_requested"
            assert lookup(first,unbound)[1]["status"]=="verification_not_requested"
            historical=lookup(first,"catalog:display-only-old-release")
            assert historical[1]["status"]=="historical_only"
            picked=selected(lookup(first,bound))
            statements.clear()
            detail=inspection.detail(app.store,picked)
            assert len(statements)==3 and all(s.lstrip().startswith("SELECT") for s in statements)
            assert any("FROM experiments" in s and exp in s for s in statements)
            assert not any("dataset:" in s or "learning_results" in s for s in statements)
            assert detail == {"scope":inspection.SCOPE,"status":"historical_measurement_verified","task":bound,
                              "updated":picked[2],"case_count":6,"input_type":"text","output_type":"num","old_acceptance":True}
            retired=inspection.detail(app.store,selected(lookup(first,unbound)))
            assert retired["status"]=="binding_unavailable" and retired["reason"]=="task_binding_not_recorded"
            assert "case_count" not in retired and "old_acceptance" not in retired
            old=inspection.detail(app.store,selected(historical))
            assert old["status"]=="historical_only" and "case_count" not in old
            raw=json.dumps([first,detail,retired,old])
            assert "PRIVATE_" not in raw and "text_len" not in raw and exp not in raw
            assert app.store.db.serialize()==original and app.store.identity()==old_identity and not app.workers
        finally:
            app.store.db.set_trace_callback(None)
            await app.close()
    asyncio.run(go())


@pytest.mark.parametrize("broken",["wrong_task","missing_receipt","too_large_seal","too_large_experiment","missing_experiment",
                                  "tampered_program","unsupported_version","future_version","old_record_replaced",
                                  "same_row_body_changed"])
def test_stale_unknown_tampered_or_oversized_proof_is_not_given_any_score(tmp_path, broken):
    async def go():
        app, task, _, eid=await real_historical(tmp_path/"eva.db",tmp_path/"lab")
        try:
            row=lookup(inspection.page(app.store),task)
            sel=selected(row)
            key=sel[0]
            artifact=app.store.get("archive",key)
            if broken=="wrong_task":
                record=app.store.get("operational","isolated-learning-check:"+eid)
                app.store.put("operational","isolated-learning-check:"+eid,{**record,"archive_task":"wrong-other"})
            elif broken=="missing_receipt":
                app.store.delete("operational","isolated-learning-check:"+eid)
            elif broken=="missing_experiment":
                app.store.delete("experiments",eid)
            elif broken=="too_large_seal":
                app.store.put("operational","isolated-learning-check:"+eid,{"huge":"x"*(inspection.SEAL_BYTES+1)})
            elif broken=="too_large_experiment":
                app.store.put("experiments",eid,{"huge":"x"*(inspection.EXPERIMENT_BYTES+1)})
            elif broken=="tampered_program":
                expr={**artifact["program"],"ast":node("const","num",value=42)}
                app.store.put("archive",key,{**artifact,"program":expr})
                sel=selected(lookup(inspection.page(app.store),task))
            elif broken in {"unsupported_version","future_version"}:
                version = True if broken == "unsupported_version" else 99
                app.store.put("archive",key,{**artifact,"behavior_probe":{**artifact["behavior_probe"],"version":version}})
                sel=selected(lookup(inspection.page(app.store),task))
            elif broken=="old_record_replaced":
                app.store.put("archive",key,{**artifact,"metadata_change":"different saved row"})
            elif broken=="same_row_body_changed":
                app.store.db.execute("UPDATE archive SET body=? WHERE id=?",
                                     (json.dumps({**artifact,"task":"silent-rewrite"}),key))
            snapshot=app.store.db.serialize()
            result=inspection.detail(app.store,sel)
            expected=("inspection_limit" if broken.startswith("too_large") else
                      "selection_changed" if broken in {"old_record_replaced","same_row_body_changed"}
                      else "binding_unavailable")
            assert result["status"]==expected and "case_count" not in result and "old_acceptance" not in result
            assert app.store.db.serialize()==snapshot and not app.workers
        finally:
            await app.close()
    asyncio.run(go())


def test_bounded_seek_order_no_count_offset_or_deserialization_of_archive_payloads(tmp_path):
    app=Store(tmp_path/"seek.db")
    try:
        with app.transaction():
            # Many same-stamp historical rows to ensure tie/order and
            # late seeks are bounded without relying on that timestamp.
            app.db.executemany("INSERT INTO archive VALUES (?,?,?)", (
                (f"probe-{n:05}",json.dumps({"task":f"fixture:{n}","behavior":[n]}),"same stamp")
                for n in range(6000)))
            app.db.execute("INSERT INTO archive VALUES (?,?,?)",("invalid","not json","same stamp"))
            app.db.execute("INSERT INTO archive VALUES (?,?,?)",
                           ("huge",json.dumps({"task":"PRIVATE_UNREADABLE_RECORD","blob":"x"*(inspection.ARCHIVE_BYTES+1)}),"same stamp"))
        nonempty=list(range(6002,0,-1)); trace=[]; steps=[]
        app.db.set_trace_callback(trace.append)
        def vm():
            steps.append(1)
            return 0
        app.db.set_progress_handler(vm,10)
        first=inspection.page(app)
        assert [int(row[0]) for row in first["rows"]]==nonempty[:20]
        assert first["rows"][0][1]["status"]=="inspection_limit" and first["rows"][0][1]["task"] is None
        assert first["rows"][1][1]["status"]=="invalid_record"
        assert first["next_before"] == 5983
        assert len(trace)==1 and "ORDER BY rowid DESC LIMIT 21" in trace[0]
        first_cost=len(steps)
        steps.clear(); trace.clear()
        deep=inspection.page(app,before=39)
        assert [int(row[0]) for row in deep["rows"]]==list(range(38,18,-1))
        assert deep["next_before"]==19 and len(trace)==1 and "WHERE rowid < 39" in trace[0]
        assert not re.search(r"COUNT\s*\(|\bOFFSET\b",trace[0],re.I)
        assert len(steps)<400 and first_cost<400
        again=inspection.page(app,before=39)
        assert again==deep
        tail=inspection.page(app,before=deep["next_before"])
        assert len(tail["rows"])==18 and tail["next_before"] is None
        assert inspection.page(app,before=1)["rows"]==[]
        assert inspection.detail(app,selected(first["rows"][0]))["status"]=="inspection_limit"
        assert inspection.detail(app,selected(first["rows"][1]))["status"]=="invalid_record"
        for cursor in (True,10**40,4.0,"12",[],{}):
            with pytest.raises(ValueError, match="無効"):
                inspection.page(app,before=cursor)
        for selection in (None,[],["something",True,"stamp"],["something",11,[]],["x"*257,1,"stamp"]):
            with pytest.raises(ValueError, match="無効"):
                inspection.detail(app,selection)
    finally:
        app.db.set_progress_handler(None,0)
        app.db.set_trace_callback(None)
        app.close()


def test_actual_window_archive_bridge_explicit_open_detail_and_no_ordinary_archive_reads(tmp_path,monkeypatch):
    database=tmp_path/"gui.db"
    async def setup():
        app,bound,unbound,eid=await real_historical(database,tmp_path/"old_lab")
        await app.close()
        return bound,unbound
    bound,unbound=asyncio.run(setup())
    qt=QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    snapshots=[]; archive_sql=[]; errors=[]
    state={"stage":"startup","done":False}
    async def shadow_start(app):
        # Actual GUI, Bridge, snapshot and storage. Background process/model
        # startup deliberately disabled to attribute any trace to the GUI.
        def trace(statement):
            if re.search(r"\b(?:FROM archive|FROM experiments)\b|isolated-learning-check:",statement,re.I):
                archive_sql.append(statement)
        app.store.db.set_trace_callback(trace)
    monkeypatch.setattr(EVA,"start",shadow_start)
    win=Window(database,tmp_path/"unused")
    win.refresh_timer.stop()
    def done():
        win._quit()
    def protect(action):
        try:
            action()
        except Exception as exc:
            errors.append(exc); done()
    def find(name):
        return win.archive_inspector.findChild(QPushButton,name)
    def open_button():
        return next(b for b in win.findChildren(QPushButton) if b.text()=="保存された評価の履歴")
    def ready(data):
        def inspect_main():
            assert win.archive_inspector is None and "archive" not in data
            win.navigation.setCurrentRow(4)
            assert win.navigation.currentItem().text()=="進化・DNA"
            state["stage"]="snapshot-before"
            win._refresh()
        protect(inspect_main)
    def result(label,value):
        def on_result():
            if label=="snapshot":
                snapshots.append(value)
                assert "archive" not in value
                if state["stage"]=="snapshot-before":
                    assert win.archive_inspector is None and not any("FROM archive" in sql for sql in archive_sql)
                    state["stage"]="list"
                    open_button().click()
                    assert win.archive_inspector is not None and win.archive_inspector.isVisible()
                elif state["stage"]=="snapshot-after":
                    assert len([sql for sql in archive_sql if "FROM archive" in sql])==3
                    assert len(snapshots)==2
                    state["done"]=True
                    done()
            if not label.startswith("archive_inspection:"):
                return
            dialog=win.archive_inspector
            if state["stage"]=="list":
                # Wait until the dialog's own signal consumer has rendered.
                state["stage"]="select-old"
                def click_old():
                    assert dialog.rows.rowCount()==3 and len(snapshots)==1
                    assert not any("隔離実験"==b.text() or "再実行"==b.text() for b in dialog.findChildren(QPushButton))
                    for i in range(3):
                        if dialog.rows.item(i,0).text()==unbound:
                            dialog.rows.selectRow(i)
                            break
                    assert not any("isolated-learning-check:" in sql for sql in archive_sql)
                    find("archiveHistoryCheck").click()
                QTimer.singleShot(0, lambda: protect(click_old))
            elif state["stage"]=="select-old":
                state["stage"]="select-current"
                def click_current():
                    assert "紐付け" in dialog.details.toPlainText() and "この版" in dialog.details.toPlainText()
                    for i in range(3):
                        if dialog.rows.item(i,0).text()==bound:
                            dialog.rows.selectRow(i)
                            break
                    find("archiveHistoryCheck").click()
                QTimer.singleShot(0,lambda: protect(click_current))
            elif state["stage"]=="select-current":
                state["stage"]="snapshot-after"
                def finish_archive():
                    assert "当時の 6 件" in dialog.details.toPlainText()
                    assert "今回の測定ではなく" in dialog.details.toPlainText()
                    assert "PRIVATE_" not in dialog.details.toPlainText()
                    assert len(snapshots)==1  # No main refresh for viewer completion.
                    dialog.close()
                    win._refresh()
                QTimer.singleShot(0,lambda: protect(finish_archive))
        protect(on_result)
    def failure(label,error):
        errors.append((label,error));done()
    win.bridge.ready.connect(ready)
    win.bridge.result.connect(result)
    win.bridge.failure.connect(failure)
    timer=QTimer();timer.setSingleShot(True);timer.timeout.connect(done);timer.start(12000)
    win.show();qt.exec();timer.stop()
    win.bridge.thread.join(7)
    assert state["done"] and not errors and not win.bridge.thread.is_alive(), (state,errors)


def test_corrupt_archive_rows_never_poison_neighbours_or_establish_a_task(tmp_path):
    store = Store(tmp_path/"bad-inputs.db")
    try:
        stamp = "same historical timestamp"
        # Both invalid UTF-8 text and syntactically valid JSON with escaped
        # lone surrogates/duplicate keys predate this defensive reader.
        bodies = [("invalid-utf8", b'{"task":"invalid-\xff"}'),
                  ("leading-surrogate", br'{"task":"\ud800"}'),
                  ("trailing-surrogate", br'{"task":"\udfff"}'),
                  ("dup-different", b'{"task":"first_label","task":"last_label"}'),
                  ("dup-same", b'{"task":"same_label","task":"same_label"}'),
                  ("dup-inner", b'{"task":"outer","private":{"a":1,"a":2}}'),
                  ("no-task", b'{"not_task":"absence"}'),
                  ("nan", b'{"task":"finite","payload":1e999}' ),
                  ("good-adjacent", '{"task":"健全な記録🌱","behavior":["DO_NOT_SHOW"]}'.encode())]
        with store.transaction():
            store.db.executemany("INSERT INTO archive VALUES (?,CAST(? AS TEXT),?)", ((k,b,stamp) for k,b in bodies))
            store.db.execute("INSERT INTO archive VALUES (CAST(? AS TEXT),?,?)",
                             (b"malformed-key-\xff",'{"task":"bad key"}',stamp))
            store.db.execute("INSERT INTO archive VALUES (?,?,CAST(? AS TEXT))",
                             ("malformed-stamp",'{"task":"bad stamp"}',b"bad-\xff"))
        before=store.db.serialize()
        inventory=inspection.page(store)
        assert len(inventory["rows"])==11
        for index,row in inventory["rows"]:
            valid = row["task"]=="健全な記録🌱"
            assert row["status"]==("historical_only" if valid else "invalid_record")
            if row["selection"]:
                detail=inspection.detail(store,row["selection"])
                assert detail["status"] == row["status"]
                assert detail.get("task") == (row["task"] if valid else None)
        payload=json.dumps(inventory,ensure_ascii=False)
        assert "健全な記録🌱" in payload and "DO_NOT_SHOW" not in payload
        assert all(s not in payload for s in ("first_label","last_label","same_label"))
        assert store.db.serialize()==before
    finally:
        store.close()


def test_window_real_bridge_target_revision_delay_aba_page_and_close(tmp_path, monkeypatch):
    database=tmp_path/"race-gui.db"
    store=Store(database)
    try:
        for n in range(24):
            store.put("archive",f"old-{n}",{"task":f"earlier:{n}","behavior":[n],"quality":.05})
    finally:
        store.close()
    async def setup():
        app,bound,unbound,eid=await real_historical(database,tmp_path/"old_lab")
        await app.close()
        return bound,unbound
    a,b=asyncio.run(setup())
    qt=QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    pending_delays=[]; bridge_requests=[]; errors=[]
    state={"stage":"start", "delay_next":False, "done":False, "held":None}
    actual_call=Bridge.call

    async def without_services(app):
        pass

    def call(bridge, name, action, *args, **kwargs):
        if not name.startswith("archive_inspection:"):
            return actual_call(bridge,name,action,*args,**kwargs)
        bridge_requests.append(name)
        if not state["delay_next"]:
            return actual_call(bridge,name,action,*args,**kwargs)
        state["delay_next"] = False
        started=threading.Event()
        release=threading.Event()
        async def captured_actual_result(app):
            actual=action(app,*args,**kwargs)
            pending_delays.append((name,actual))
            started.set()
            while not release.is_set():
                await asyncio.sleep(.004)
            return actual
        state["held"]=(name,started,release)
        return actual_call(bridge,name,captured_actual_result)

    monkeypatch.setattr(EVA,"start",without_services)
    monkeypatch.setattr(Bridge,"call",call)
    win=Window(database,tmp_path/"not-used")
    win.refresh_timer.stop()

    def quit_view():
        if state["held"]:
            state["held"][-1].set()
        win._quit()

    def guarded(action):
        try:
            action()
        except Exception as exc:
            errors.append(exc)
            quit_view()

    def open_history():
        next(btn for btn in win.findChildren(QPushButton) if btn.text()=="保存された評価の履歴").click()

    def dialog():
        assert win.archive_inspector is not None
        return win.archive_inspector

    def control(object_name):
        return dialog().findChild(QPushButton,object_name)

    def select(label):
        widget=dialog().rows
        pos=next(i for i in range(widget.rowCount()) if widget.item(i,0).text()==label)
        widget.selectRow(pos)

    def body():
        return dialog().details.toPlainText()

    def defer_until_started(action):
        def check(remaining=125):
            if state["held"][1].is_set():
                guarded(action)
            elif remaining:
                QTimer.singleShot(8,lambda: check(remaining-1))
            else:
                guarded(lambda: pytest.fail("actual Bridge request never entered"))
        check()

    def delay(active_stage, mutate):
        state["stage"]=active_stage
        state["delay_next"]=True
        select(a)
        control("archiveHistoryCheck").click()
        assert state["held"] is not None and body()==""
        defer_until_started(mutate)

    def change_to_b(aba=False):
        select(b)
        assert body()=="" and not control("archiveHistoryCheck").isEnabled()
        if aba:
            select(a)
            assert body()=="" and not control("archiveHistoryCheck").isEnabled()
        assert pending_delays[-1][1]["record"]["task"]==a
        state["held"][-1].set()

    def close_and_reopen_during_a():
        view=dialog()
        assert view.isVisible()
        control("archiveHistoryClose").click()
        assert not view.isVisible() and body()==""
        count=len(bridge_requests)
        open_history()
        assert view.isVisible() and view.rows.rowCount()==0 and body()==""
        assert len(bridge_requests)==count
        assert pending_delays[-1][1]["record"]["task"]==a
        state["held"][-1].set()

    def began(_snapshot):
        state["stage"]="first-page"
        win.navigation.setCurrentRow(4)
        guarded(open_history)

    def result(name,value):
        if not name.startswith("archive_inspection:"):
            return
        QTimer.singleShot(0,lambda: guarded(lambda: rendered(name,value)))

    def rendered(name,value):
        match state["stage"]:
            case "first-page":
                assert dialog().rows.rowCount()==20 and body()==""
                select(a);state["stage"]="shown-a";control("archiveHistoryCheck").click()
            case "shown-a":
                assert f"対象：{a}" in body() and "当時の 6 件" in body()
                select(b)
                assert body()=="" and control("archiveHistoryCheck").isEnabled()
                state["stage"]="shown-b";control("archiveHistoryCheck").click()
            case "shown-b":
                assert f"対象：{b}" in body() and "当時の 6 件" not in body()
                delay("late-to-b",change_to_b)
            case "late-to-b":
                assert body()=="" and control("archiveHistoryCheck").isEnabled()
                delay("late-aba",lambda:change_to_b(True))
            case "late-aba":
                assert body()=="" and control("archiveHistoryCheck").isEnabled()
                state["stage"]="new-a";control("archiveHistoryCheck").click()
            case "new-a":
                assert f"対象：{a}" in body()
                state["stage"]="page-two";control("archiveHistoryNext").click()
                assert body()==""
            case "page-two":
                assert dialog().rows.rowCount()==7 and body()==""
                assert not control("archiveHistoryCheck").isEnabled()
                state["stage"]="returned-page";control("archiveHistoryPrevious").click()
            case "returned-page":
                assert dialog().rows.rowCount()==20 and body()==""
                assert not control("archiveHistoryCheck").isEnabled()
                delay("closing-late-a",close_and_reopen_during_a)
            case "closing-late-a":
                # Old callback retired; only the new page request may render.
                assert body()=="" and dialog().rows.rowCount() in (0,20)
                state["stage"]="clean-reopen"
            case "clean-reopen":
                assert dialog().rows.rowCount()==20 and body()==""
                assert not control("archiveHistoryCheck").isEnabled()
                state["done"]=True
                quit_view()

    def failure(name,error):
        errors.append((name,error));quit_view()

    win.bridge.ready.connect(began)
    win.bridge.result.connect(result)
    win.bridge.failure.connect(failure)
    timer=QTimer();timer.setSingleShot(True);timer.timeout.connect(quit_view);timer.start(12000)
    win.show();qt.exec();timer.stop()
    win.bridge.thread.join(7)
    assert state["done"] and not errors and not win.bridge.thread.is_alive(),(state,errors)
