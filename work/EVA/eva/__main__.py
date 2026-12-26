from __future__ import annotations

import argparse
import asyncio
import json
import logging
import logging.handlers
import os
import shutil
import sys
from pathlib import Path


def arguments():
    parser = argparse.ArgumentParser(description="EVA")
    parser.add_argument("--data-dir", type=Path, default=Path(os.environ.get("EVA_DATA_DIR", "data")))
    parser.add_argument("--experiment-dir", type=Path, default=Path(os.environ.get("EVA_EXPERIMENT_DIR", "experiments")))
    parser.add_argument("--probe", action="store_true", help="print hardware and local inference availability")
    parser.add_argument("--headless-seconds", type=float, help="run the cognitive background for a finite duration")
    parser.add_argument("--peer-url", help="join a trusted EVA as a replica instead of starting a primary identity")
    parser.add_argument("--device-id")
    parser.add_argument("--ca", type=Path)
    parser.add_argument("--peer-once", action="store_true")
    parser.add_argument("--peer-work", action="store_true")
    parser.add_argument("--daily", action="store_true", help="run the separated daily desktop profile")
    parser.add_argument("--public-research", action="store_true", help="enable read-only public research for the daily profile")
    parser.add_argument("--public-provider", action="append", choices=["Crossref", "Wikipedia", "arXiv", "Web"],
                        help="allow only these public providers (default Crossref, Wikipedia, arXiv and Web)")
    parser.add_argument("--web-frontend", help="DuckDuckGo HTML, Wiby or authorized SearXNG HTML search page "
                        "for browser Web (default DuckDuckGo chain when Web is enabled)")
    parser.add_argument("--meta-approval", type=Path, help="separately signed learning-source evaluation")
    parser.add_argument("--meta-signer", help="independently trusted learning evaluator public key in hex")
    parser.add_argument("--evaluation-inbox", type=Path, help="local folder for externally signed Daily evaluation material")
    parser.add_argument("--protected-training-inbox", type=Path, help="accept signed public training only")
    parser.add_argument("--evaluation-signer", help="independently trusted Ed25519 public key, in hex")
    parser.add_argument("--export-protected-nomination", help="export one pending candidate from stopped Daily")
    parser.add_argument("--apply-protected-verdict", type=Path, help="consume a signed verdict while Daily is stopped")
    parser.add_argument("--assess-protected-nomination", help="owner-run stopped assessment in the dedicated WSL evaluator")
    parser.add_argument("--protected-verdict-signer", help="separately enrolled evaluator public key, in hex")
    parser.add_argument("--protected-verdict-inbox", type=Path, help="read signed verdicts before starting protected Daily")
    return parser.parse_args()


def log_to(directory):
    directory.mkdir(parents=True, exist_ok=True)
    handler = logging.handlers.RotatingFileHandler(directory / "eva.log", maxBytes=1_500_000,
                                                   backupCount=2, encoding="utf-8")
    logging.basicConfig(level=logging.INFO, handlers=[handler],
                        format="%(asctime)s %(levelname)s %(name)s %(message)s", force=True)
    logging.getLogger("httpx").setLevel(logging.WARNING)


async def probe(path):
    import platform
    import tempfile
    from .memory import Store
    from .resources import Resources
    from .intelligence.backends import InferenceBackend

    path.mkdir(parents=True, exist_ok=True)
    candidate = [("llama.cpp", "http://127.0.0.1:8080"), ("ollama", "http://127.0.0.1:11434")]

    async def inspect(kind, url):
        backend = InferenceBackend(kind, url)
        try:
            online = await backend.health()
            models = await backend.list_models() if online else []
            return {"kind": kind, "online": online, "models": [model["id"] for model in models]}
        except Exception as exc:
            return {"kind": kind, "online": False, "error": str(exc)}
        finally:
            await backend.close()

    with tempfile.TemporaryDirectory(dir=path, prefix="eva-probe-") as temp:
        store = Store(Path(temp) / "probe.db")
        resources = Resources(store)
        try:
            details = {"os": platform.platform(), "python": sys.version.split()[0], **resources.telemetry,
                       "ollama_executable": shutil.which("ollama"), "llama_server_executable": shutil.which("llama-server"),
                       "backends": await asyncio.gather(*(inspect(*item) for item in candidate))}
            print(json.dumps(details, indent=2, ensure_ascii=False))
        finally:
            resources.close()
            store.close()


async def headless(database, scratch, seconds):
    from .app import EVA

    eva = EVA(database, scratch)
    try:
        await eva.start()
        await asyncio.sleep(seconds)
        identity, genome = eva.store.identity(), eva.store.genome()
        print(json.dumps({"id": identity["id"], "generation": genome["generation"],
                         "history": len(eva.store.rows("history", 1000)), "skills": len(genome["inherited_skill_ids"])},
                         ensure_ascii=False))
    finally:
        await eva.close()


async def peer_mode(args):
    import getpass
    from .distributed import Peer, Replica
    from .intelligence.backends import InferenceBackend, InferenceRequest
    from .kernel import digest
    from .laboratory import evaluate_worker

    if not args.device_id:
        raise ValueError("同期端末には --device-id が必要です")
    token = os.environ.get("EVA_DEVICE_TOKEN") or getpass.getpass("EVA device token: ")
    db = args.data_dir / "replicas" / (digest([args.peer_url, args.device_id])[:18] + ".db")
    replica = Replica(db)
    connection = Peer(replica, args.peer_url, args.device_id, token, ca=str(args.ca) if args.ca else None)

    async def jobs(role, payload):
        if role == "experiment":
            return await evaluate_worker(payload["programs"], payload["inputs"], payload.get("skills", {}), args.experiment_dir)
        if role == "infer":
            for kind, url in [("llama.cpp", "http://127.0.0.1:8080"), ("ollama", "http://127.0.0.1:11434")]:
                client = InferenceBackend(kind, url)
                try:
                    if not await client.health():
                        continue
                    for candidate in await client.list_models():
                        key = candidate["id"]
                        caps = await client.capabilities(key, candidate)
                        if caps.get("chat"):
                            value = await client.generate(key, InferenceRequest(payload["task_type"], payload["messages"],
                                                          token_budget=768, timeout=65), caps)
                            return {"output": value, "model": key}
                except Exception:
                    continue
                finally:
                    await client.close()
            raise RuntimeError("端末で利用可能なローカル推論モデルがありません")
        raise PermissionError("未対応の分散処理です")

    try:
        outcome = await connection.run(jobs=jobs if args.peer_work else None,
            once=args.peer_once, status=lambda value: print(value, flush=True))
        if outcome:
            print(json.dumps(outcome, indent=2, ensure_ascii=False))
    finally:
        replica.close()


def _apply_protected_verdict(args, database, lock):
    import sqlite3
    import stat
    from .learning.daily_verdict_transfer import LIMIT
    from .learning.daily_profile_lease import consume_locked

    try:
        if not stat.S_ISREG(args.apply_protected_verdict.lstat().st_mode):
            raise PermissionError("regular_file_required")
        with args.apply_protected_verdict.open("rb") as file:
            wire = file.read(LIMIT + 1)
        result = consume_locked(database, args.experiment_dir, wire,
                                pinned_key=args.protected_verdict_signer, held=lock.isLocked)
    except (OSError, ValueError, sqlite3.Error):
        print("EVA_DAILY_VERDICT_REFUSED", file=sys.stderr)
        return 2
    print("EVA_DAILY_VERDICT_" + result["status"].upper())
    return 0


def stale_lock_removable(pid, hostname, *, local_hostname=None, pid_exists=None):
    """True only for a lock left by a dead process on THIS host.

    A lock recorded on another host (shared/synced profile folder) must
    never be removed from here: its pid means nothing locally, and the
    other host may still be running EVA on the same profile.
    """
    import socket
    if not hostname:
        return False
    recorded = hostname.casefold().rstrip(".")
    local = (local_hostname or socket.gethostname()).casefold().rstrip(".")
    # Qt records QHostInfo::localHostName, which may be the FQDN form
    # of the same host socket.gethostname() reports short (or the
    # reverse); either form of THIS host matches, another host does not.
    if recorded != local and recorded.split(".")[0] != local.split(".")[0]:
        return False
    if pid_exists is None:
        try:
            import psutil
            pid_exists = psutil.pid_exists
        except Exception:
            return False  # cannot prove the holder is dead; keep the lock
    try:
        return not pid_exists(pid)
    except Exception:
        return False


def main():
    args = arguments()
    learning_revision = None
    if bool(args.meta_approval) != bool(args.meta_signer) or (args.meta_approval and
            (not args.daily or args.protected_training_inbox or args.apply_protected_verdict
             or args.assess_protected_nomination or args.export_protected_nomination)):
        raise SystemExit("学習器変更は通常Dailyの専用プロファイルと、独立承認・公開鍵が必要です。")
    if args.meta_approval:
        from .learning.meta_source import load_approved
        try:
            learning_revision = load_approved(args.meta_approval, args.meta_signer)
        except (OSError, KeyError, ValueError, TypeError) as exc:
            raise SystemExit("学習器変更の独立承認を確認できません。") from exc
    offline_verdict = args.apply_protected_verdict is not None
    nomination = args.export_protected_nomination
    assessment = args.assess_protected_nomination
    offline = offline_verdict or nomination is not None or assessment is not None
    cold_inbox = args.protected_verdict_inbox is not None
    if ((offline_verdict or assessment is not None or cold_inbox) != bool(args.protected_verdict_signer)
            or sum((offline_verdict, nomination is not None, assessment is not None)) > 1
            or cold_inbox and (offline or not args.daily or not args.protected_training_inbox)
            or offline and (not args.daily or args.public_research or args.public_provider or args.web_frontend
                                   or args.evaluation_inbox or args.protected_training_inbox
                                   or args.evaluation_signer)):
        raise SystemExit("停止中のDaily専用プロファイルと独立評価者の公開鍵を指定してください。")
    if (args.evaluation_inbox and args.protected_training_inbox
            or bool(args.evaluation_inbox or args.protected_training_inbox) != bool(args.evaluation_signer)
            or (args.evaluation_inbox or args.protected_training_inbox) and not args.daily):
        raise SystemExit("通常稼働で独立評価の受領先と署名公開鍵をセットで指定してください。")
    # No provider list opens every public channel, Web included, with the
    # default DuckDuckGo chain; an explicit list narrows it. Naming a search
    # frontend still requires the daily profile and public-research opt-in.
    if args.web_frontend and (not args.daily or not args.public_research
            or args.headless_seconds is not None):
        raise SystemExit("Web検索の検索先指定には通常Daily GUIと公開調査許可が必要です。")
    if args.daily and (args.public_provider or args.web_frontend):
        from .daily import resolve_input_channels
        try:
            resolve_input_channels(args.public_provider, args.web_frontend)
        except ValueError as exc:
            raise SystemExit(str(exc) + "検索先は承認済みHTTPS /searchページを指定してください。") from exc
    args.data_dir = args.data_dir.resolve()
    args.experiment_dir = args.experiment_dir.resolve()
    if offline:
        from .research.public_lane import read
        if read(args.data_dir / "daily-profile.json") != {"format": "eva-daily/1"}:
            raise SystemExit("EVA_DAILY_PROTECTED_PROFILE_NOT_FOUND")
    else:
        args.data_dir.mkdir(parents=True, exist_ok=True)
    if args.daily:
        from .daily import profile
        if args.peer_url or args.probe or args.headless_seconds is not None or not args.experiment_dir.is_relative_to(
                args.data_dir) or args.experiment_dir == args.data_dir:
            raise SystemExit("通常稼働版には専用の保存先と、その配下の実験フォルダーが必要です。")
        if not offline:
            profile(args.data_dir)
    # The file log is opened only after the single-instance lock is held
    # (below), so a refused second start cannot interleave into the
    # running EVA's log. Probe/peer keep their own logging here.
    if not offline and (args.probe or args.peer_url):
        log_to(args.data_dir)
    if args.probe:
        asyncio.run(probe(args.data_dir))
        return 0
    if args.peer_url:
        try:
            asyncio.run(peer_mode(args))
        except KeyboardInterrupt:
            return 0
        return 0

    if assessment is not None:
        from .learning.daily_operator_pipe import native_wsl
        from .learning.daily_profile_lease import assess_while_stopped
        from .learning.daily_protected_receipt import _hex
        if os.name != "nt" or not _hex(args.protected_verdict_signer) or not _hex(assessment):
            print("EVA_DAILY_OPERATOR_REFUSED", file=sys.stderr)
            return 2
        try:
            result = assess_while_stopped(args.data_dir / "eva.db", args.experiment_dir, assessment,
                pinned_key=args.protected_verdict_signer, transport=native_wsl)
        except (OSError, ValueError, EOFError, RuntimeError):
            print("EVA_DAILY_OPERATOR_REFUSED", file=sys.stderr)
            return 2
        print("EVA_DAILY_VERDICT_" + result["status"].upper())
        return 0

    from PySide6.QtCore import QLockFile

    database = args.data_dir / "eva.db"
    lock = QLockFile(str(args.data_dir / "eva.lock"))
    # Qt's timed stale detection must stay off: with a stale time set,
    # tryLock itself may steal a lock whose holder is merely slow to
    # refresh it, letting two EVAs run on one profile.  A crashed EVA
    # is handled explicitly below instead: the recorded pid must be
    # dead AND the recorded hostname must be this host before the
    # leftover lock file is removed by hand.
    lock.setStaleLockTime(0)
    if not lock.tryLock(0):
        holder = ""
        try:
            ok, pid, hostname, appname = lock.getLockInfo()
            if ok:
                holder = f"（pid {pid}、{hostname}、{appname}）"
                if stale_lock_removable(pid, hostname) \
                        and lock.removeStaleLockFile() and lock.tryLock(0):
                    holder = None  # stale lock from a crashed EVA; proceed
                    if args.daily:
                        from .lifecycle import LifecycleLog
                        LifecycleLog(args.data_dir).record(
                            "stale_lock_removed",
                            route="single_instance_lock",
                            detail={"previous_pid": pid,
                                    "hostname": hostname})
        except Exception:
            holder = holder or ""
        if holder is not None:
            message = (f"この保存領域のEVAはすでに稼働しています{holder}。"
                       f"保存先: {args.data_dir}。"
                       "二重起動はしません。止める場合は Stop-Daily.ps1、"
                       "状態確認は Status-Daily.ps1 を使ってください。")
            if args.daily:
                # A refused second start is part of the lifecycle
                # story ("why didn't it come up?"); append-only, so
                # writing beside the running instance is safe.
                from .lifecycle import LifecycleLog
                LifecycleLog(args.data_dir).record(
                    "start_refused", route="single_instance_lock",
                    reason=message)
            if args.headless_seconds is not None or args.daily:
                print(message, file=sys.stderr)
            else:
                from PySide6.QtWidgets import QApplication, QMessageBox
                qt = QApplication(sys.argv[:1])
                QMessageBox.warning(None, "EVA", message)
            return 2
    try:
        if not offline:
            log_to(args.data_dir)
        if nomination is not None:
            import sqlite3
            from .learning.daily_nomination_transfer import export
            try:
                wire = export(database, nomination, exclusive=lock.isLocked)
            except (OSError, ValueError, sqlite3.Error, KeyError, TypeError, RecursionError):
                print("EVA_DAILY_NOMINATION_REFUSED", file=sys.stderr)
                return 2
            sys.stdout.buffer.write(wire)
            return 0
        if offline_verdict:
            return _apply_protected_verdict(args, database, lock)
        if cold_inbox:
            import sqlite3
            from .learning.daily_profile_lease import apply_inbox_before_start
            try:
                outcomes = apply_inbox_before_start(database, args.experiment_dir, args.protected_verdict_inbox,
                    training_signer=args.evaluation_signer, verdict_signer=args.protected_verdict_signer, lock=lock)
            except (OSError, ValueError, sqlite3.Error):
                print("EVA_DAILY_VERDICT_INBOX_REFUSED", file=sys.stderr)
                return 2
            for outcome in outcomes:
                print("EVA_DAILY_VERDICT_" + outcome["status"].upper(), flush=True)
        if args.headless_seconds is not None:
            from .kernel import uid
            from .lifecycle import LifecycleLog, record_start
            lifecycle = LifecycleLog(args.data_dir, uid())
            record_start(lifecycle, route="headless",
                         detail={"seconds": args.headless_seconds})
            complete = False
            try:
                asyncio.run(headless(database, args.experiment_dir,
                                     args.headless_seconds))
                complete = True
                lifecycle.record("stop_requested",
                                 route="headless_duration")
            except KeyboardInterrupt:
                lifecycle.record("stop_requested",
                                 route="keyboard_interrupt")
                return 0
            finally:
                lifecycle.record("shutdown_completed",
                                 route="headless_close",
                                 detail={"complete": complete})
                lifecycle.record("exit_completed", route="headless_exit",
                                 detail={"exit_code": 0})
            return 0
        from .gui import run_gui
        if args.daily:
            from .daily import Daily
            return run_gui(database, args.experiment_dir, daily=Daily(args.data_dir,
                authorize_public=args.public_research, evaluation_inbox=args.evaluation_inbox,
                evaluation_signer=args.evaluation_signer, public_providers=args.public_provider,
                protected_training_inbox=args.protected_training_inbox, web_frontend=args.web_frontend,
                approved_learning_revision=learning_revision,
                fresh_profile=not database.exists() and not database.with_name("eva.db.backup").exists() and not database.with_name("eva.db.backup.1").exists()))
        return run_gui(database, args.experiment_dir)
    finally:
        lock.unlock()


if __name__ == "__main__":
    raise SystemExit(main())
