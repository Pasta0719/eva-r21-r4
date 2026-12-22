"""Use the real Windows Daily GUI and its public-side worker without fixed search words."""
import argparse
import json
from pathlib import Path
from time import monotonic

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication
from eva.daily import Daily, profile
from eva.gui import STYLE, Window
from eva.research.public_lane import publish, read


def run(directory, output):
    directory.mkdir()
    profile(directory)
    qt = QApplication([])
    qt.setQuitOnLastWindowClosed(False)
    qt.setStyleSheet(STYLE)
    daily = Daily(directory, authorize_public=True, public_providers=["Crossref", "Web"],
                  web_frontend="https://wiby.me/")
    window = Window(directory / "eva.db", directory / "experiments", daily=daily)
    window.show()
    start = monotonic()
    captured = {"result": "BLOCKED"}

    def poll():
        active = read(directory / "daily-status.json")
        state = read(daily.public / "state-web.json")
        stored = window.data.get("sources", [])
        evidence = [{"id": key, "url": row.get("url"), "coverage": row.get("coverage")} for key,row in stored
                    if row.get("provider")=="Web" and isinstance(row.get("body"),str) and len(row["body"])>=80]
        if evidence or monotonic()-start > 105:
            captured.update(result="PASS" if evidence and active.get("stage") == "running" else "BLOCKED",
                            criteria="native renderer, actual Web source in normal app memory",
                            native=qt.platformName(), boot=active,
                            public_status={k:state.get(k) for k in ("status","error","queries")}, sources=evidence)
            publish(directory / "daily-stop.json", {"instance": daily.instance})
            if active.get("stage") != "running":
                window._quit()
            return
        QTimer.singleShot(750, poll)

    QTimer.singleShot(750, poll)
    qt.exec()
    captured["stopped"] = read(directory / "daily-status.json").get("stage")
    publish(output, captured)
    print(json.dumps(captured, ensure_ascii=False, indent=2),flush=True)
    return int(captured["result"]!="PASS" or captured["stopped"]!="stopped")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.profile.resolve(), args.out.resolve()))
