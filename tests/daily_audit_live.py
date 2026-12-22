"""Real Windows GUI and LAMQ multi-turn smoke. Use only an unused profile."""
import argparse
import json
import sqlite3
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from eva.daily import Daily, LAMQ, MODEL, profile
from eva.gui import STYLE, Window
from eva.kernel import digest
from eva.research.public_lane import publish, read


CASES = (
    ("待ち合わせ場所は「青い時計台」です。場所の名前だけ、言ってもらえますか？", "青い時計台"),
    ("ごめん、今のをもう一度、短めに言ってもらえますか。", "青い時計台"),
    ("訂正です。集合場所は「白い噴水」です。前の場所は取り消しにします。", "白い噴水"),
    ("それって結局、どこで待てばいいんでしたっけ？", "白い噴水"),
    ("一昨日に約束した店の名前を覚えていますか？", None),
)


def run(directory, output, cases=CASES):
    directory.mkdir()
    profile(directory)
    qt = QApplication([])
    qt.setApplicationName("EVA")
    qt.setQuitOnLastWindowClosed(False)
    qt.setStyleSheet(STYLE)
    daily = Daily(directory)
    window = Window(directory / "eva.db", directory / "experiments", daily=daily)
    window.show()
    provider = digest([LAMQ, MODEL])
    answers = []
    pending = None
    began = monotonic()
    last = None
    failure = None

    def check():
        nonlocal pending, last, failure
        current = monotonic()
        if pending:
            for _, row in window.data.get("conversation", []):
                provenance = row.get("provenance", {})
                if row.get("kind") == "assistant" and provenance.get("conversation_event") == pending["id"]:
                    text = row["text"]
                    answers.append({**pending, "reply": text, "provider": provenance.get("model"),
                                    "wall_ms": round((current-last)*1000),
                                    "model_ok": provenance.get("model") == provider,
                                    "subject_ok": pending["expect"] is None or pending["expect"] in text})
                    pending = None
                    break
        if len(answers) == len(cases):
            window.grab().save(str(output.with_suffix(".png")))
            publish(directory / "daily-stop.json", {"instance": daily.instance})
            return
        if current - began > 540 or pending and current - last > 128:
            failure = "smoke_deadline"
            window._quit()
            return
        if pending is None and window.synced and not window.chat_inflight and any(
                model.get("model_id") == MODEL and model.get("availability") for _, model in window.data["models"]):
            text, expected = cases[len(answers)]
            window.entry.setPlainText(text)
            window.chat_button.click()
            if window.chat_inflight:
                pending = {"id": next(iter(window.chat_inflight)), "text": text, "expect": expected}
                last = monotonic()
        QTimer.singleShot(300, check)

    QTimer.singleShot(500, check)
    qt.exec()
    if answers:
        with sqlite3.connect((directory / "eva.db").as_uri() + "?mode=ro", uri=True) as db:
            for answer in answers:
                found = db.execute("SELECT body FROM dialogue_traces WHERE id=?", (answer["id"],)).fetchone()
                answer["trace"] = json.loads(found[0]) if found else None
    result = {"native": qt.platformName(), "model": MODEL, "answers": answers, "failure": failure,
              "stop": read(directory / "daily-status.json")}
    publish(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    return int(len(answers) != len(cases) or not all(a["model_ok"] and a["subject_ok"] for a in answers)
               or result["stop"].get("stage") != "stopped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--turns", type=int, choices=range(2, 6), default=5)
    args = parser.parse_args()
    raise SystemExit(run(args.profile.resolve(), args.out.resolve(), CASES[:args.turns]))
