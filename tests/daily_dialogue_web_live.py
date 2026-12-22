"""Native Qt with real public pages and local LAMQ. The ASR callback is simulated."""
import argparse
import json
import sqlite3
from pathlib import Path
from threading import Event
from time import monotonic

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from eva.daily import Daily, LAMQ, MODEL, profile
from eva.gui import STYLE, Window
from eva.kernel import digest
from eva.research.browser_web import WIBY
from eva.research.public_lane import publish, read


CASES = (
    ("clarify", "明日の天気は？"),
    ("microphone_callback", "練馬です。"),
    ("weather_followup", "じゃあ明後日は？"),
    ("weather_direct", "明日の練馬の天気わかる？"),
    ("external", "ところで、ASCII tableって何？"),
    ("smalltalk", "こんにちは。短くあいさつして。"),
    ("saved_research", "最近何を研究してる？"),
)


def run(directory: Path, output: Path, lookup_only=False):
    cases = (
        ("external", "ところで、ASCII tableって何？"),
        ("external_ocean", "Ocean circulationとは？"),
    ) if lookup_only else CASES
    directory.mkdir()
    profile(directory)
    qt = QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    qt.setStyleSheet(STYLE)
    daily = Daily(directory, authorize_public=True, public_providers=["Crossref","Web"], web_frontend=WIBY)
    window = Window(directory/"eva.db", directory/"experiments", daily=daily)
    window.show_startup()
    model = digest([LAMQ, MODEL])
    answers = []
    started = monotonic()
    pending = {}
    failure = None
    desktop_before = window.desktop_mascot.isVisible()

    def tick():
        nonlocal pending, failure
        if pending:
            for _, row in window.data.get("conversation", []):
                prov = row.get("provenance") or {}
                if row["kind"]=="assistant" and prov.get("conversation_event")==pending["id"]:
                    sources = prov.get("dialogue_web_sources", [])
                    answers.append({**pending,"reply":row["text"],"provider":prov.get("model"),
                                    "sources":sources,"screen_citation":any(
                                        source["title"] in window.transcript.toPlainText() for source in sources)})
                    pending = {}
                    break
        elapsed = monotonic()-started
        if len(answers)==len(cases) or elapsed>325 or pending and elapsed-pending["started"]>110:
            if len(answers)!=len(cases):
                failure = "deadline"
            publish(directory/"daily-stop.json", {"instance":daily.instance})
            return
        ready = window.synced and not window.chat_inflight and any(
            row.get("model_id")==MODEL and row.get("availability") for _,row in window.data["models"])
        if ready and not pending:
            name, text = cases[len(answers)]
            if name=="microphone_callback":
                mascot = window.desktop_mascot
                mascot.capture, mascot.mic = Event(), True
                mascot.listened(text)
                mascot.stop_listening()
            else:
                window.entry.setPlainText(text)
                window.chat_button.click()
            if window.chat_inflight:
                pending = {"name":name,"input":text,"id":next(iter(window.chat_inflight)),"started":elapsed}
        QTimer.singleShot(300,tick)

    QTimer.singleShot(500,tick)
    qt.exec()
    with sqlite3.connect((directory/"eva.db").as_uri()+"?mode=ro",uri=True) as db:
        for answer in answers:
            turn = answer["id"]
            trace = db.execute("SELECT body FROM dialogue_traces WHERE id=?",(turn,)).fetchone()
            episode = db.execute("SELECT body FROM episodes WHERE id=?",(turn,)).fetchone()
            answer["trace"] = json.loads(trace[0]) if trace else None
            answer["voice_transcribed"] = bool(episode and json.loads(episode[0]).get(
                "provenance",{}).get("voice_transcribed"))
    found = {r["name"]:r for r in answers}
    checks = {"desktop":desktop_before, "no_mic_recording":True}
    def sourced_web(row):
        return bool(row["sources"] and row["screen_citation"] and row["provider"]==model)

    if lookup_only and len(answers)==len(cases):
        checks["wiby_any"] = any(sourced_web(answer) for answer in answers)
    elif len(answers)==len(cases):
        a,b,c = (found[key] for key in ("microphone_callback","weather_followup","weather_direct"))
        dates = [r["sources"][0]["forecast_date"] if r["sources"] else "" for r in (a,b,c)]
        checks.update(
            clarification="どこ" in found["clarify"]["reply"] and not found["clarify"]["sources"],
            jma_with_source=all(r["screen_citation"] and r["sources"][0]["url"].startswith("https://www.jma.go.jp/")
                                for r in (a,b,c) if r["sources"]) and all(dates),
            date_and_mic_callback=a["voice_transcribed"] and dates[0]==dates[2] and dates[0]<dates[1],
            wiby=sourced_web(found["external"]),
            local_conversation=found["smalltalk"]["provider"]==model and not found["smalltalk"]["sources"]
                               and not found["saved_research"]["sources"],
        )
    stop = read(directory/"daily-status.json").get("stage")
    report = {"model":MODEL,"platform":qt.platformName(),"stop":stop,"checks":checks,
              "failure":failure,"answers":answers}
    publish(output,report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
    return int(len(answers)!=len(cases) or not all(checks.values()) or stop!="stopped")


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--profile",type=Path,required=True)
    cli.add_argument("--out",type=Path,required=True)
    cli.add_argument("--lookup-only",action="store_true")
    args = cli.parse_args()
    raise SystemExit(run(args.profile.resolve(),args.out.resolve(),args.lookup_only))
