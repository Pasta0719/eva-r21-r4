"""Reproduce the study-request leak via normal GUI startup with a scripted model."""
import argparse
import json
from pathlib import Path
from time import monotonic

import httpx
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from eva.daily import Daily, LAMQ, MODEL, profile
from eva.gui import STYLE, Window
from eva.kernel import digest
from eva.research import public_lane


def run(directory, output, expect_legacy):
    directory.mkdir()
    profile(directory)
    sent = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"data":[{"id":MODEL, "context_length":8192}]})
        messages = json.loads(request.content)["messages"]
        try:
            packet = json.loads(messages[-1]["content"])
        except ValueError:
            return httpx.Response(200, json={"choices":[{"message":{"content":"こんにちは。お話しできます。"},
                                                       "finish_reason":"stop"}]})
        menu = packet.get("available_actions", [])
        if not menu:
            return httpx.Response(400)
        ref = next(iter(packet.get("sources", [])), {})
        action = "share" if ref and "share" in menu else "defer" if ref and "defer" in menu else "wait"
        sent.append({"action":action,"menu":menu,"origin":packet.get("session",{}).get("origin")})
        plan = {"action":action,"goal":"全文の必要条件を確認する","question":"全文から採取条件を確認できるか？",
                "hypothesis":"抄録だけでは採取条件が分からない","understanding":"暫定的な比較",
                "missing":"全文の採取手順","reason":"公開記録に採取条件の記載がない",
                "source":ref.get("id",""),"quote":ref.get("text","")[:46].strip()}
        if action=="share":
            plan["human_message"]="全文資料のファイル名を教えていただけますか。"
        return httpx.Response(200, json={"choices":[{"message":{"content":json.dumps(plan,ensure_ascii=False)},
                                                   "finish_reason":"stop"}]})

    class FixtureProfile(Daily):
        def configure(self, app):
            super().configure(app)
            app.resources.pressure = lambda *_: .1
            app.configure(semantic_memory=False)
            app.registry.transports[LAMQ] = httpx.MockTransport(handler)
            self.permit(True)
            batch = {"epoch":self.epoch, "query":"river sediment", "at":"mock-packet",
                     "sources":[public_lane.source({"DOI":"10.1234/fixture",
                         "title":["River sediment"],"abstract":"River sediment sampling was recorded at two stations."})]}
            self.ingest(app, {"batches":[{**batch,"id":digest(batch)}]})
            self.permit(False)

    qt = QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    qt.setStyleSheet(STYLE)
    daily = FixtureProfile(directory)
    window = Window(directory/"eva.db",directory/"experiments",daily=daily)
    window.show()
    started = monotonic()
    chat = False
    outcome = {}

    def inspect(app):
        rows = app.store.rows("operational", 24, kind="cognition_session")
        study = next((row for _,row in rows if row["seed"]["table"]=="research_followup"),{})
        journal = study.get("journal", [])
        leak = any(item.get("kind")=="human_notice" for item in journal)
        parked = any(item.get("kind")=="research_deferred" for item in journal)
        other = any(row["seed"]["table"]!="research_followup" for _,row in rows)
        return {"leak":leak,"parked":parked,"other_session":other,
                "native_policy":app._autonomous_research,"journal":journal}

    def received(name, value):
        if name=="notice_fixture":
            outcome.update(value)
    window.bridge.result.connect(received)

    def tick():
        nonlocal chat
        if window.synced:
            window.bridge.call("notice_fixture",inspect)
        if not chat and (outcome.get("leak") or outcome.get("parked")):
            window.entry.setPlainText("こんにちは。")
            window.chat_button.click()
            chat = True
        answered = "お話しできます" in window.transcript.toPlainText()
        if (answered and (outcome.get("other_session") or expect_legacy)) or monotonic()-started>48:
            outcome.update(chat=answered, offers=sent,
                           notice_visible="全文資料のファイル名を教えていただけますか" in window.transcript.toPlainText())
            public_lane.publish(directory/"daily-stop.json", {"instance":daily.instance})
            if not window.synced:
                window._quit()
            return
        QTimer.singleShot(250,tick)

    QTimer.singleShot(250,tick)
    qt.exec()
    outcome["stopped"]=public_lane.read(directory/"daily-status.json").get("stage")
    public_lane.publish(output,outcome)
    print(json.dumps(outcome,ensure_ascii=False,indent=2),flush=True)
    ok=(outcome.get("leak") is expect_legacy and outcome.get("notice_visible") is expect_legacy
        and outcome.get("chat") is True and outcome["stopped"]=="stopped"
        and (expect_legacy or outcome.get("parked") is True and outcome.get("other_session") is True))
    return int(not ok)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--expect-legacy",action="store_true")
    args=parser.parse_args()
    raise SystemExit(run(args.profile.resolve(),args.out.resolve(),args.expect_legacy))
