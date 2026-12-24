"""Resident automatic reviewer for generated evaluation drafts.

Separate process, separate key: this resident holds only the reviewer
private key, never the issuer key, and signs a draft only when the
full mechanical re-check in daily_supply_review.auto_review_problems
passes -- request/policy/exposure binding, independently recomputed
answers, disjoint protected atoms, answer diversity -- under the
operator's explicit standing grant (reviewer/auto-review-standing.json,
written by daily_supply_provision.py --authorize-auto-review).  A draft
that fails is refused with named reason codes and never signed; manual
phrase signing (daily_supply_review.py) remains available.

The supply resident generates drafts and consumes signed reviews; this
resident turns drafts into signed reviews.  Neither process can do the
other's job, so EVA cannot obtain material from a test it authored or
approved itself.
"""
import argparse
import json
import os
from pathlib import Path
import sys
import time

from daily_evaluation_supply import (
    ChangeLogger, InstanceLock, acquire_or_takeover, code_stamp,
    holder_path, read_holder, read_takeover, should_yield,
    takeover_path, watch_stamp)
from daily_supply_review import auto_review_once


def reviewer_stamp():
    """Content stamp of the auto-reviewer code this process runs."""
    here = Path(__file__).resolve().parent
    paths = [Path(__file__).resolve(),
             here / "daily_supply_review.py",
             here / "daily_material_author.py",
             here / "daily_evaluation_supply.py"]
    try:
        import eva.cognition as cognition
        package = Path(cognition.__file__).resolve().parent
        paths += sorted(package.glob("*.py"))
        paths += sorted((package.parent / "learning").glob("*.py"))
    except Exception:
        pass
    return code_stamp(paths)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="evaluator root, e.g. C:\\EVA-Eval")
    parser.add_argument("--profile", type=Path, required=True,
                        help="EVA profile dir (request/exposure binding)")
    parser.add_argument("--watch", action="store_true")
    parser.add_argument("--interval", type=float, default=30.0,
                        help="watch polling interval in seconds (default 30)")
    args = parser.parse_args(argv)
    if not 0 < args.interval <= 3600:
        parser.error("--interval must be within (0, 3600] seconds")
    root = args.root.resolve()
    profile = args.profile.resolve()
    for label, path in (
            ("reviewer key", root / "reviewer" / "reviewer.pem"),
            ("standing grant",
             root / "reviewer" / "auto-review-standing.json"),
            ("drafts dir", root / "reviewer" / "drafts"),
            ("reviewed dir", root / "reviewer" / "reviewed")):
        if not path.exists():
            raise SystemExit(
                f"auto reviewer preflight failed: {label} missing: {path} "
                "(run daily_supply_provision.py --authorize-all first)")
    stamp = reviewer_stamp()
    lock = InstanceLock(root / "reviewer" / "review.lock", stamp=stamp)
    try:
        outcome = acquire_or_takeover(lock, watch=args.watch, stamp=stamp)
    except (RuntimeError, OSError):
        outcome = "refused"
    if outcome == "already_current":
        print("An auto reviewer running the current code already holds "
              "the review lock; not starting a duplicate.", flush=True)
        return 0
    if outcome != "acquired":
        holder = read_holder(holder_path(lock.path)) or {}
        raise SystemExit(
            "Another auto reviewer holds the review lock and did not "
            "yield to this newer instance; refusing to run two "
            "reviewers on one root. The holder may predate the "
            "takeover protocol: stop it (Stop-Supply.ps1, or the pid "
            f"in {holder_path(lock.path)}: {holder.get('pid')}) and "
            "start again.")
    logger = ChangeLogger(
        emit=None if args.watch else
        (lambda line: print(line, file=sys.stderr, flush=True)))
    last_stamp = None
    last_run = 0.0
    try:
        while True:
            if args.watch and should_yield(
                    read_takeover(takeover_path(lock.path)),
                    os.getpid(), stamp):
                logger.log({"auto_reviewer_yielding_to_replacement": True})
                try:
                    takeover_path(lock.path).unlink()
                except OSError:
                    pass
                raise SystemExit(3)
            stamp_now = watch_stamp(
                [profile / "evaluation-requests.json",
                 profile / "evaluation-exposure.json",
                 root / "reviewer" / "auto-review-standing.json"],
                [root / "reviewer" / "drafts"])
            if args.watch and stamp_now == last_stamp \
                    and time.time() - last_run < args.interval:
                time.sleep(min(2.0, args.interval))
                continue
            last_stamp = stamp_now
            last_run = time.time()
            if args.watch:
                lock.heartbeat()
            try:
                result = auto_review_once(root, profile)
            except Exception as exc:
                if not args.watch:
                    raise
                logger.log({"auto_review_error": type(exc).__name__,
                            "detail": str(exc)[:200]})
            else:
                if args.watch:
                    logger.log(result)
                else:
                    print(json.dumps(result, ensure_ascii=False),
                          flush=True)
            if not args.watch:
                return 0
            time.sleep(min(2.0, args.interval))
    finally:
        lock.release()


if __name__ == "__main__":
    raise SystemExit(main())
