"""Offscreen actual Settings widgets and Bridge -> EVA.configure, no providers."""
import json
import sqlite3

import pytest
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QPushButton

from eva.app import EVA
from eva.cognition import calculation_forecast, prediction_origin
from eva.gui import Window


@pytest.mark.parametrize("legacy_orphan",[False,True])
def test_normal_settings_default_and_independent_opt_ins(tmp_path,monkeypatch,legacy_orphan):
    database=tmp_path/"eva.db"
    if legacy_orphan:
        old=EVA(database,tmp_path/"old")
        old.configure(**{prediction_origin.SETTING:True})  # invalid partial settings written by older Python callers
        old.store.close()
    qt=QApplication.instance() or QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    updates=[]
    real=EVA.configure
    def configure(app,**changes):
        real(app,**changes)
        updates.append((app.settings.get(calculation_forecast.SETTING),app.settings.get(prediction_origin.SETTING)))
    async def without_services(app):
        # Only skip background process/provider startup: actual GUI, bridge,
        # database, settings save transaction and configure are exercised.
        pass
    monkeypatch.setattr(EVA,"configure",configure)
    monkeypatch.setattr(EVA,"start",without_services)
    win=Window(database,tmp_path/"lab")
    errors=[]
    status={"stage":0,"done":False}
    def done():
        win._quit()
    def save_button():
        return next(button for button in win.findChildren(QPushButton) if button.text()=="設定を保存")
    def ready(data):
        try:
            assert not data["settings"].get(calculation_forecast.SETTING,False)
            assert not win.forecast_record.isChecked() and not win.forecast_review.isChecked()
            assert not win.forecast_review.isEnabled() and not updates
            win.navigation.setCurrentRow(win.navigation.count()-1)
            assert win.navigation.currentItem().text()=="設定"
            win.forecast_record.click()
            assert win.forecast_record.isChecked() and win.forecast_review.isEnabled()
            assert not win.forecast_review.isChecked() and not updates
            save_button().click()
        except Exception as exc:
            errors.append(exc); done()
    def result(label,data):
        if label!="settings":
            return
        try:
            status["stage"]+=1
            if status["stage"]==1:
                assert updates==[(True,False)]
                win.forecast_review.click()
                assert win.forecast_review.isChecked() and updates==[(True,False)]
                save_button().click()
            elif status["stage"]==2:
                assert updates==[(True,False),(True,True)]
                win.forecast_record.click()
                assert not win.forecast_review.isEnabled() and not win.forecast_review.isChecked()
                assert updates[-1]==(True,True)
                save_button().click()
            elif status["stage"]==3:
                assert updates==[(True,False),(True,True),(False,False)]
                status["done"]=True
                done()
        except Exception as exc:
            errors.append(exc); done()
    def failure(label,detail):
        errors.append((label,detail)); done()
    win.bridge.ready.connect(ready)
    win.bridge.result.connect(result)
    win.bridge.failure.connect(failure)
    timer=QTimer(); timer.setSingleShot(True); timer.timeout.connect(done); timer.start(15000)
    win.show(); qt.exec(); timer.stop()
    win.bridge.thread.join(7)
    assert status["done"] and not errors and not win.bridge.thread.is_alive(), (status,errors)
    with sqlite3.connect(database) as db:
        saved=json.loads(db.execute("SELECT body FROM operational WHERE id='settings'").fetchone()[0])
        assert saved[calculation_forecast.SETTING] is False and saved[prediction_origin.SETTING] is False
        assert not db.execute("SELECT 1 FROM events WHERE json_extract(body,'$.event_type')='prediction_error'").fetchone()
