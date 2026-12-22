"""Bounded Windows Qt smoke test against a new disposable daily profile."""
import argparse
import json
import sys
from pathlib import Path

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from eva.daily import Daily, profile
from eva.gui import STYLE, Window
from eva.research.public_lane import publish, read


def main():
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--profile", required=True, type=Path)
    args.add_argument("--out", required=True, type=Path)
    args.add_argument("--boot", required=True, type=int)
    values = args.parse_args()
    values.profile.mkdir(parents=True, exist_ok=True)
    values.out.mkdir(parents=True, exist_ok=True)
    profile(values.profile)
    qt = QApplication(sys.argv[:1])
    qt.setApplicationName("EVA")
    qt.setQuitOnLastWindowClosed(False)
    qt.setStyleSheet(STYLE)
    results = []

    def boot(number):
        daily = Daily(values.profile, authorize_public=True)
        window = Window(values.profile / "eva.db", values.profile / "experiments", daily=daily)
        status_file = values.profile / "daily-status.json"
        checks = 0

        def check():
            nonlocal checks
            checks += 1
            status = read(status_file)
            if (window.synced and window.isVisible() and status.get("stage") == "running"
                    and status.get("instance") == daily.instance):
                image = window.grab()
                if not image.save(str(values.out / f"qt-boot-{number}.png")):
                    window._quit()
                    return
                portrait = [w for w in window.findChildren(type(window.identity))
                            if w.pixmap() is not None and not w.pixmap().isNull()]
                results.append({"boot": number, "platform": qt.platformName(), "portrait": bool(portrait),
                                "window": window.windowTitle(), "ready": status})
                publish(values.profile / "daily-stop.json", {"instance": daily.instance})
            elif checks < 50:
                QTimer.singleShot(250, check)
            else:
                window._quit()

        window.show()
        QTimer.singleShot(250, check)
        qt.exec()
        stopped = read(status_file)
        assert results and results[-1]["portrait"]
        assert stopped["stage"] == "stopped" and stopped["instance"] == daily.instance
        results[-1]["stopped"] = stopped
        window.deleteLater()
        qt.processEvents()

    boot(values.boot)
    print(json.dumps(results[0], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
