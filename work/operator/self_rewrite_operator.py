"""Operator deployment for the self-rewrite gate (MASTER_SPEC 11.1-11.6).

EVA archives proposals in its profile; nothing applies from the session.
This operator tool, run on the host outside EVA, drives the protected
side:

  provision       create the self-rewrite root (verdict key, probe set
                  generated on this machine, generations/state dirs)
  list / show     archived proposals merged with operator workflow state
  evaluate        isolated copy + startup import + held-out capability
                  probes compared with the pre-change baseline; passing
                  tests alone never adopt
  verdict         a human types the confirmation phrase and the verdict
                  is signed with the evaluator key (manual path)
  auto / watch    resident cycle like the supply process: evaluate each
                  new proposal in isolation, sign the independent
                  verdict automatically when the held-out probes pass
                  (reject/hold otherwise), adopt while EVA is stopped
                  (pre-start), and write the result back to EVA's
                  profile so the next packet shows it
  adopt           only from a signed passing verdict, only while EVA is
                  stopped, with generation snapshot + post-adopt health
                  check and immediate rollback on failure
  rollback        restore a generation (EVA stopped)
  verify-startup  pre-start health check; rolls back adopted generations
                  newest-first until the tree boots again

Layout under --root (outside repo and profile):
  verdict/verdict.pem   evaluator signing key (never printed/committed)
  public/verdict.pub.hex
  probes/probes.json    generated held-out probes incl. expected values
  generations/          gate generation snapshots
  state/<id>.json       operator workflow state (no probe inputs/expected)

The proposal payload persisted by archive_proposal is what gets
re-proposed against the current tree here; a proposal archived before
payload persistence (or whose base has moved) cannot be evaluated and is
reported as such instead of being guessed at.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey, Ed25519PublicKey)
from cryptography.hazmat.primitives.serialization import load_pem_private_key

from eva import self_rewrite
from eva.kernel import canonical
from daily_evaluation_supply import paths_overlap
from daily_supply_provision import ensure_key, write_atomic
import self_rewrite_probes as probes_module

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = REPO_ROOT / "work" / "EVA" / "eva"
VERDICT_FORMAT = "eva-self-rewrite-verdict/1"
HEX32 = re.compile(r"[0-9a-f]{32}")


# -- locations -------------------------------------------------------------

def _dirs(root):
    return {name: root / name for name in
            ("verdict", "public", "probes", "generations", "state")}


def _check_root(root, profile, source_root):
    root = Path(root).resolve()
    for label, other in (("repository", REPO_ROOT),
                         ("EVA profile", Path(profile).resolve()
                          if profile else None),
                         ("source tree", Path(source_root).resolve())):
        if other is not None and paths_overlap(root, other):
            raise SystemExit(
                f"self-rewrite root must be outside the {label} "
                f"(root={root}, {label}={other})")
    return root


def eva_running(profile):
    """True when the daily runtime reports running and looks alive.

    Source writes (adopt/rollback/verify-startup rollback) must never
    land under a running EVA.  The status file is republished every two
    seconds while running; a stale ``running`` record with a dead pid is
    a crashed instance, not a running one.
    """
    if not profile:
        return False
    status = Path(profile) / "daily-status.json"
    try:
        data = json.loads(status.read_text(encoding="utf8"))
    except (OSError, ValueError):
        return False
    if data.get("stage") != "running":
        return False
    pid = data.get("pid")
    if isinstance(pid, int) and pid > 0 and _pid_alive(pid):
        return True
    try:
        return time.time() - status.stat().st_mtime < 30
    except OSError:
        return False


def _pid_alive(pid):
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import ctypes
        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        ctypes.windll.kernel32.CloseHandle(handle)
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _refuse_if_running(profile, action):
    if eva_running(profile):
        raise SystemExit(
            f"EVA is running; refusing to {action} under a running "
            "instance. Stop EVA first (Stop-Daily.ps1).")


# -- archived proposals ------------------------------------------------------

def archived_proposals(profile):
    """Proposal records from the profile DB, read-only (never initializes
    or writes EVA's store)."""
    db_path = Path(profile) / "eva.db"
    if not db_path.is_file():
        return []
    rows = []
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as db:
        try:
            found = db.execute(
                "SELECT id, body FROM operational WHERE id LIKE ?",
                (self_rewrite.PREFIX + "%",)).fetchall()
        except sqlite3.Error:
            return []
    for key, body in found:
        try:
            record = json.loads(body)
        except ValueError:
            continue
        if isinstance(record, dict) and record.get("kind") == self_rewrite.KIND:
            rows.append(record)
    # Proposal-time order (adoption order): oldest proposal first.
    # Records from before proposed_at existed sort first by id, as
    # they were proposed before any timestamped record.
    def proposal_time(record):
        stamp = record.get("proposed_at") or record.get("at")
        if isinstance(stamp, (int, float)):
            return (1, float(stamp), str(record.get("id")))
        history = record.get("history") or []
        times = [h.get("at") for h in history if isinstance(h, dict)
                 and isinstance(h.get("at"), (int, float))]
        if times:
            return (1, float(min(times)), str(record.get("id")))
        return (0, 0.0, str(record.get("id")))
    rows.sort(key=proposal_time)
    return rows


def _find_archived(profile, proposal_id):
    proposal_id = str(proposal_id).strip().lower()
    matches = [record for record in archived_proposals(profile)
               if record.get("id") == proposal_id
               or str(record.get("id", "")).startswith(proposal_id)]
    if len(matches) != 1:
        raise SystemExit(
            f"proposal id {proposal_id!r} matches {len(matches)} archived "
            "proposals; use list and the full id")
    return matches[0]


# -- operator state ----------------------------------------------------------

def _state_path(root, proposal_id):
    if not HEX32.fullmatch(str(proposal_id)):
        raise SystemExit(f"invalid proposal id: {proposal_id!r}")
    return root / "state" / (proposal_id + ".json")


def _load_state(root, proposal_id):
    path = _state_path(root, proposal_id)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf8"))
    except (OSError, ValueError):
        raise SystemExit(f"operator state unreadable: {path}") from None


def _save_state(root, state):
    path = _state_path(root, state["proposal_id"])
    path.parent.mkdir(parents=True, exist_ok=True)
    write_atomic(path, canonical(state).encode())


def _sanitize_test_result(result):
    """Strip probe inputs/expected/baseline values before persisting or
    printing: held-out material stays in the probe file only."""
    if not isinstance(result, dict):
        return {}
    return {key: value for key, value in result.items()
            if key not in {"expected", "got", "baseline", "probes"}}


def _writeback(profile, record, state=None):
    """Write the operator result back into EVA's archived proposal
    record (WAL, one key, payload preserved) so EVA's next packet
    shows status/feedback/verdict instead of silence.  Probe inputs
    and expected values are never written back."""
    if not profile or not isinstance(record, dict) \
            or not HEX32.fullmatch(str(record.get("id", ""))):
        return False
    db_path = Path(profile) / "eva.db"
    if not db_path.is_file():
        return False
    key = self_rewrite.PREFIX + record["id"]
    try:
        with sqlite3.connect(str(db_path), timeout=10) as db:
            db.execute("PRAGMA busy_timeout=5000")
            row = db.execute(
                "SELECT body FROM operational WHERE id = ?",
                (key,)).fetchone()
            if not row:
                return False
            current = json.loads(row[0])
            if not isinstance(current, dict) \
                    or current.get("kind") != self_rewrite.KIND:
                return False
            verdict = record.get("verdict") or {}
            updated = {**current,
                       "status": record.get("status"),
                       "reason": record.get("reason", ""),
                       "feedback": record.get("feedback"),
                       "test_result": _sanitize_test_result(
                           record.get("test_result")),
                       "verdict": ({k: verdict.get(k) for k in (
                           "adopt", "evaluator", "evidence_ref", "at")}
                           if verdict else current.get("verdict")),
                       "generation": record.get("generation")
                       or current.get("generation"),
                       "history": record.get("history")
                       or current.get("history"),
                       "operator_status": (state or {}).get("status"),
                       "operator_updated_at":
                           datetime.now(timezone.utc).isoformat()}
            db.execute("UPDATE operational SET body = ? WHERE id = ?",
                       (json.dumps(updated, ensure_ascii=False), key))
            db.commit()
        return True
    except (sqlite3.Error, ValueError) as exc:
        # Callers ignore the return value; at least leave the reason
        # in the operator log instead of silence in EVA's packet.
        print(json.dumps({"status": "writeback_failed",
                          "id": record.get("id"),
                          "reason": f"{type(exc).__name__}: {exc}"[:300]},
                         ensure_ascii=False), flush=True)
        return False


def _sign_envelope(root, record, *, adopt, evaluator, evidence_ref,
                   note=""):
    key_path = root / "verdict" / "verdict.pem"
    if key_path.is_symlink() or not key_path.is_file():
        raise SystemExit("verdict key missing; run provision first")
    key = load_pem_private_key(key_path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise SystemExit("verdict key is not Ed25519")
    pinned = (root / "public" / "verdict.pub.hex").read_text(
        encoding="utf8").strip()
    if key.public_key().public_bytes_raw().hex() != pinned:
        raise SystemExit("verdict key does not match pinned public key")
    verdict = {
        "format": VERDICT_FORMAT,
        "proposal_id": record["id"],
        "new_sha256": record["new_sha256"],
        "adopt": bool(adopt),
        "evidence_ref": evidence_ref,
        "evaluator": evaluator,
        "note": note,
        "at": datetime.now(timezone.utc).isoformat(),
    }
    return {"verdict": verdict,
            "signature": key.sign(canonical(verdict).encode()).hex()}


# -- gate reconstruction -------------------------------------------------------

def _gate(root, source_root):
    return self_rewrite.SelfRewriteGate(
        source_root, generations_dir=root / "generations")


def _reconstruct(root, profile, source_root, archived, *, replay=True):
    """Re-propose the archived payload and replay operator state.

    Returns (gate, record, state).  The re-proposal must reproduce the
    archived id; a moved base or a missing payload is reported, never
    worked around.  ``replay=False`` returns the fresh ``proposed``
    record without replaying the stored test result, which is how a
    proposal held for lack of probes is re-evaluated from scratch once
    probes exist; a stored verdict is never discarded this way (the
    caller checks for one first).
    """
    payload = archived.get("proposal_payload")
    if not isinstance(payload, dict):
        raise SystemExit(
            "proposal has no persisted payload (archived before payload "
            "persistence); it cannot be reconstructed for evaluation")
    digest = hashlib.sha256(json.dumps(
        payload, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if archived.get("proposal_payload_sha256") not in (None, digest):
        raise SystemExit("proposal payload hash mismatch; refusing")
    gate = _gate(root, source_root)
    record = gate.propose(**payload)
    if record["id"] != archived.get("id"):
        raise SystemExit(
            "re-proposal does not reproduce the archived proposal "
            f"(archived={archived.get('id')}, now={record['id']}, "
            f"status={record['status']}, reason={record.get('reason')}); "
            "the base tree has probably moved")
    if record["status"] != "proposed":
        return gate, record, _load_state(root, record["id"])
    state = _load_state(root, record["id"])
    if replay and state and state.get("test_result") is not None:
        stored = state["test_result"]
        record = gate.evaluate(
            record["id"], test_runner=lambda isolated, target: stored)
    if replay and state and state.get("verdict") and \
            record["status"] == "pending_external_review":
        verdict = _verified_verdict(root, state["verdict"])
        record = gate.submit_verdict(record["id"], verdict)
    return gate, record, state


def _verified_verdict(root, envelope):
    """Verify a stored signed verdict against the pinned evaluator key."""
    if not isinstance(envelope, dict) or set(envelope) != {"verdict", "signature"}:
        raise SystemExit("stored verdict envelope invalid")
    verdict = envelope["verdict"]
    if not isinstance(verdict, dict) or verdict.get("format") != VERDICT_FORMAT:
        raise SystemExit("stored verdict format invalid")
    pinned = (root / "public" / "verdict.pub.hex").read_text(
        encoding="utf8").strip()
    if not re.fullmatch(r"[0-9a-f]{64}", pinned):
        raise SystemExit("pinned verdict public key invalid")
    try:
        Ed25519PublicKey.from_public_bytes(bytes.fromhex(pinned)).verify(
            bytes.fromhex(envelope["signature"]),
            canonical(verdict).encode())
    except (InvalidSignature, ValueError):
        raise SystemExit("stored verdict signature invalid; refusing") from None
    return verdict


# -- commands ------------------------------------------------------------------

def provision(root, profile, source_root, *, regenerate_probes=False):
    root = _check_root(root, profile, source_root)
    for folder in _dirs(root).values():
        folder.mkdir(parents=True, exist_ok=True)
    key, key_created = ensure_key(root / "verdict" / "verdict.pem")
    public = key.public_key().public_bytes_raw().hex()
    write_atomic(root / "public" / "verdict.pub.hex",
                 (public + "\n").encode())
    probe_data = probes_module.load_probes(root)
    probes_created = probes_backup = None
    if probe_data is None or regenerate_probes:
        generated = probes_module.generate_probes(source_root)
        _, backup = probes_module.store_probes(
            root, generated, regenerate=regenerate_probes)
        probe_data = generated
        probes_created = True
        probes_backup = str(backup) if backup else None
    return {
        "root": str(root),
        "verdict_public_key": public,
        "verdict_key_created": key_created,
        "probes": len(probe_data.get("probes", [])),
        "probes_created": bool(probes_created),
        "probes_backup": probes_backup,
        "probes_sha256": probes_module.probes_sha256(root),
    }


def list_proposals(root, profile):
    rows = []
    for archived in archived_proposals(profile):
        state = None
        if HEX32.fullmatch(str(archived.get("id", ""))):
            state = _load_state(root, archived["id"])
        rows.append({
            "id": archived.get("id"),
            "target": archived.get("target"),
            "archived_status": archived.get("status"),
            "operator_status": (state or {}).get("status"),
            "payload": isinstance(archived.get("proposal_payload"), dict),
            "generation": (state or {}).get("generation"),
        })
    return rows


def show_proposal(root, profile, source_root, proposal_id):
    archived = _find_archived(profile, proposal_id)
    state = _load_state(root, archived["id"]) \
        if HEX32.fullmatch(str(archived.get("id", ""))) else None
    return {
        "archived": archived,
        "operator_state": state,
        "eva_running": eva_running(profile),
    }


def evaluate_proposal(root, profile, source_root, proposal_id, *, timeout=60):
    archived = _find_archived(profile, proposal_id)
    prior = _load_state(root, archived["id"]) \
        if HEX32.fullmatch(str(archived.get("id", ""))) else None
    # A proposal held only because too few independent probes ran is
    # re-evaluated from scratch (its stored test result is not replayed)
    # once probes are provisioned; a signed verdict is never discarded.
    held_for_probes = bool(prior) and not prior.get("verdict") and (
        prior.get("status") in ("held_no_probes",
                                "held_no_improvement_evidence", "held",
                                "held_exhausted",
                                self_rewrite.INCONCLUSIVE_STATUS)
        or (prior.get("status") == "rejected" and (
            self_rewrite.is_environmental_test_result(
                prior.get("test_result"))
            or prior.get("reason")
            == "independent_evaluation_unavailable")))
    gate, record, state = _reconstruct(
        root, profile, source_root, archived, replay=not held_for_probes)
    if record["status"] != "proposed":
        return {**record, "operator_note": "already evaluated or refused"}
    probe_data = probes_module.load_probes(root)
    if probe_data is None:
        raise SystemExit(
            "no probe set provisioned; run provision first "
            "(probes are generated on this machine, never committed)")
    selected = probes_module.select_probes(
        probe_data, record["target"],
        record["declaration"]["changed_symbols"])
    runner = self_rewrite.regression_test_runner(
        probes=selected, baseline_root=source_root,
        timeout=timeout, compile_all=True,
        verification=(record.get("claim") or {}).get("verification"))
    record = gate.evaluate(record["id"], test_runner=runner)
    state = {
        "proposal_id": record["id"],
        "target": record["target"],
        "status": record["status"],
        "reason": record.get("reason", ""),
        "test_result": _sanitize_test_result(record.get("test_result")),
        "probes_run": len(selected),
        "changed_symbols": record["declaration"]["changed_symbols"],
        "probe_ids": [probe["id"] for probe in selected],
        "probes_sha256": probes_module.probes_sha256(root),
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "held_count": (prior or {}).get("held_count", 0),
        "error_count": (prior or {}).get("error_count", 0),
        "verdict": (state or {}).get("verdict"),
        "generation": (state or {}).get("generation"),
    }
    _save_state(root, state)
    _writeback(profile, record, state)
    return {**record, "test_result": state["test_result"],
            "probes_run": len(selected)}


def sign_verdict(root, profile, source_root, proposal_id, *, adopt,
                 evaluator, evidence_ref=None, note="", input_fn=input,
                 out=print):
    """Human-confirmed, evaluator-signed verdict (manual path;
    the resident auto cycle signs on probe evidence instead)."""
    archived = _find_archived(profile, proposal_id)
    gate, record, state = _reconstruct(root, profile, source_root, archived)
    if record["status"] != "pending_external_review":
        raise SystemExit(
            f"proposal is {record['status']}, not pending_external_review; "
            "evaluate first (a passing isolated test is required before "
            "any verdict)")
    if not str(evaluator or "").strip():
        raise SystemExit("--evaluator is required")
    if not evidence_ref:
        evidence = canonical({
            "proposal_id": record["id"],
            "test_result": (state or {}).get("test_result"),
            "probes_sha256": (state or {}).get("probes_sha256")})
        evidence_ref = "self-rewrite-state:" + hashlib.sha256(
            evidence.encode()).hexdigest()
    out(json.dumps({
        "proposal_id": record["id"], "target": record["target"],
        "claim": record["claim"], "declaration": record["declaration"],
        "test_result": _sanitize_test_result(record.get("test_result")),
        "adopt": adopt, "evaluator": evaluator,
        "evidence_ref": evidence_ref,
    }, ensure_ascii=False, indent=2))
    phrase = f"VERDICT {record['id'][:8]} {'ADOPT' if adopt else 'REJECT'}"
    typed = input_fn(f"Type '{phrase}' to sign this verdict: ").strip()
    if typed != phrase:
        raise SystemExit("verdict not signed")
    key_path = root / "verdict" / "verdict.pem"
    if key_path.is_symlink() or not key_path.is_file():
        raise SystemExit("verdict key missing; run provision first")
    key = load_pem_private_key(key_path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise SystemExit("verdict key is not Ed25519")
    pinned = (root / "public" / "verdict.pub.hex").read_text(
        encoding="utf8").strip()
    if key.public_key().public_bytes_raw().hex() != pinned:
        raise SystemExit("verdict key does not match pinned public key")
    verdict = {
        "format": VERDICT_FORMAT,
        "proposal_id": record["id"],
        "new_sha256": record["new_sha256"],
        "adopt": bool(adopt),
        "evidence_ref": evidence_ref,
        "evaluator": evaluator,
        "note": note,
        "at": datetime.now(timezone.utc).isoformat(),
    }
    envelope = {"verdict": verdict,
                "signature": key.sign(canonical(verdict).encode()).hex()}
    record = gate.submit_verdict(record["id"], verdict)
    if record.get("verdict_refused"):
        raise SystemExit("verdict refused: " + record["verdict_refused"])
    state = {**(state or {}), "proposal_id": record["id"],
             "target": record["target"], "status": record["status"],
             "reason": record.get("reason", ""), "verdict": envelope}
    _save_state(root, state)
    _writeback(profile, record, state)
    return record


def adopt_proposal(root, profile, source_root, proposal_id):
    _refuse_if_running(profile, "adopt a self-rewrite")
    archived = _find_archived(profile, proposal_id)
    gate, record, state = _reconstruct(root, profile, source_root, archived)
    if record["status"] != "ready_to_adopt":
        raise SystemExit(
            f"proposal is {record['status']}, not ready_to_adopt; "
            "adoption requires a signed passing verdict")
    record = gate.adopt(
        record["id"],
        health_check=lambda tree: self_rewrite.health_check(tree))
    state = {**(state or {}), "proposal_id": record["id"],
             "target": record["target"], "status": record["status"],
             "reason": record.get("reason", ""),
             "generation": record.get("generation"),
             "adopted_at": datetime.now(timezone.utc).isoformat()
             if record["status"] == "adopted" else (state or {}).get("adopted_at")}
    _save_state(root, state)
    _writeback(profile, record, state)
    return record


AUTO_EVALUATOR = "independent-probe-evaluator"
# Minimum held-out probes for an automatic verdict.  The catalogue is
# 9 functions x 3 probes = 27, selection caps at 24 and excludes only
# changed symbols in the target module (at most 3 functions x 3), so a
# provisioned set normally selects 18-24.  A floor of 8 therefore never
# blocks a healthy set, but a token handful of probes (a truncated or
# mostly-dropped set) cannot carry an adoption; such a proposal holds
# and is re-evaluated automatically once enough probes exist.
MIN_PROBES = 8


def _provision_if_needed(root, profile, source_root):
    if (root / "verdict" / "verdict.pem").is_file() \
            and probes_module.load_probes(root) is not None:
        return None
    return provision(root, profile, source_root)


# A proposal that stays held (no probes, base moved, payload missing,
# repeated environmental failure) ends after this many held cycles
# instead of being retried forever: terminal held_exhausted with the
# last reason recorded and written back.  The same change can be
# re-proposed after that (archive_proposal revives it).
MAX_HELD_CYCLES = 20
_TERMINAL_STATUSES = {"adopted", "rolled_back", "rejected", "refused",
                      "held_exhausted"}


def _is_environmental(state, archived):
    for record in (state or {}, archived or {}):
        if record.get("status") == self_rewrite.INCONCLUSIVE_STATUS:
            return True
        if record.get("status") == "rejected" and (
                self_rewrite.is_environmental_test_result(
                    record.get("test_result"))
                or record.get("reason")
                == "independent_evaluation_unavailable"):
            return True
    return False


def _record_held(root, profile, archived, state, status, reason, extra=None):
    """Save/write back a held outcome, exhausting after MAX cycles."""
    proposal_id = archived["id"]
    count = int((state or {}).get("held_count") or 0) + 1
    feedback = None
    if count >= MAX_HELD_CYCLES:
        status = "held_exhausted"
        reason = f"held_exhausted after {count} held cycles: {reason}"
        feedback = {"retryable": True,
                    "hint": "保持が続いたため終了した。同じ変更を再提案すれば再評価できる。"}
    held = {**(state or {}), **(extra or {}),
            "proposal_id": proposal_id,
            "target": archived.get("target"),
            "status": status, "reason": reason, "held_count": count}
    _save_state(root, held)
    _writeback(profile, {**archived, "status": status, "reason": reason,
                         **({"feedback": feedback} if feedback else {})},
               held)
    return {"id": proposal_id, "status": status, "reason": reason,
            "held_count": count}


def _auto_one(root, profile, source_root, archived, *, timeout=60):
    """One proposal through evaluate -> verdict -> adopt.

    Returns a result dict, or None when the proposal is terminal and
    skipped.  Proposals are processed in proposal-time order by the
    caller, so adoption order is proposal order.
    """
    proposal_id = archived.get("id")
    if not HEX32.fullmatch(str(proposal_id or "")):
        return None
    state = _load_state(root, proposal_id)
    # A re-proposal after held exhaustion / environmental failure
    # revives the archived record to proposed; the stale terminal
    # operator state must not seal it again.
    revived = archived.get("status") == "proposed" and bool(state) and (
        state.get("status") in ("held_exhausted",
                                self_rewrite.INCONCLUSIVE_STATUS)
        or _is_environmental(state, None))
    if revived:
        state = {**state, "status": "proposed", "held_count": 0,
                 "error_count": 0, "test_result": None, "verdict": None}
        _save_state(root, state)
    if state and state.get("status") in _TERMINAL_STATUSES \
            and not _is_environmental(state, archived):
        return None
    if archived.get("status") in _TERMINAL_STATUSES \
            and not _is_environmental(state, archived):
        return None
    try:
        if state and state.get("status") == "held_no_probes" \
                and not state.get("verdict"):
            # Held only for lack of probes: return to re-evaluation
            # automatically once enough probes are provisioned,
            # instead of replaying the probe-less test result
            # forever.  While probes are still short, stay held
            # without re-running the isolated evaluation each cycle.
            probe_data = probes_module.load_probes(root)
            changed = state.get("changed_symbols") or (
                archived.get("declaration") or {}).get(
                    "changed_symbols") or ()
            selected = probes_module.select_probes(
                probe_data, archived.get("target"), changed) \
                if probe_data else []
            if len(selected) < MIN_PROBES:
                return _record_held(
                    root, profile, archived, state, "held_no_probes",
                    "independent probes insufficient "
                    f"({len(selected)} available, {MIN_PROBES} "
                    "required); holding instead of adopting",
                    extra={"probes_available": len(selected),
                           "probes_sha256":
                               probes_module.probes_sha256(root)})
            record = evaluate_proposal(
                root, profile, source_root, proposal_id, timeout=timeout)
            state = _load_state(root, proposal_id)
        elif not state or state.get("status") == "proposed" \
                or _is_environmental(state, archived) \
                or archived.get("status") in (
                    "held", self_rewrite.INCONCLUSIVE_STATUS):
            # Environmental failures (timeout/baseline/runner) are
            # re-evaluated from scratch, never replayed as a rejection.
            record = evaluate_proposal(
                root, profile, source_root, proposal_id, timeout=timeout)
            state = _load_state(root, proposal_id)
        else:
            _, record, state = _reconstruct(
                root, profile, source_root, archived)
    except SystemExit as exc:
        # Base moved / payload missing: hold with the reason recorded
        # and returned to EVA, never crash the cycle.
        return _record_held(root, profile, archived, state, "held",
                            str(exc)[:300])
    if record["status"] == self_rewrite.INCONCLUSIVE_STATUS:
        return _record_held(
            root, profile, archived, state,
            self_rewrite.INCONCLUSIVE_STATUS,
            record.get("reason") or "evaluation_inconclusive",
            extra={"test_result": _sanitize_test_result(
                record.get("test_result"))})
    if record["status"] == "pending_external_review":
        test = (state or {}).get("test_result") or {}
        probes_run = (state or {}).get("probes_run") or 0
        improvement = test.get("improvement") or {}
        if test.get("passed") is True and probes_run >= MIN_PROBES \
                and improvement.get("verified") is True:
            evidence = canonical({
                "proposal_id": record["id"],
                "test_result": test,
                "improvement": improvement,
                "probes_run": probes_run,
                "probes_sha256": (state or {}).get("probes_sha256")})
            envelope = _sign_envelope(
                root, record, adopt=True, evaluator=AUTO_EVALUATOR,
                evidence_ref="self-rewrite-probes:" + hashlib.sha256(
                    evidence.encode()).hexdigest(),
                note="isolated compile-all + startup import + "
                     "held-out probes + target behaviour vs baseline "
                     "+ measured improvement passed")
            gate, record, state = _reconstruct(
                root, profile, source_root, archived)
            record = gate.submit_verdict(
                record["id"], envelope["verdict"])
            state = {**(state or {}), "proposal_id": record["id"],
                     "target": record["target"],
                     "status": record["status"],
                     "reason": record.get("reason", ""),
                     "verdict": envelope}
            _save_state(root, state)
            _writeback(profile, record, state)
        elif probes_run < MIN_PROBES:
            return _record_held(
                root, profile, archived, state, "held_no_probes",
                "independent probes insufficient "
                f"({probes_run} run, {MIN_PROBES} required); "
                "holding instead of adopting")
        else:
            # Probes passed but the claimed improvement was not
            # measured (no verification declaration, or no baseline
            # comparison): the claim alone never carries adoption.
            return _record_held(
                root, profile, archived, state,
                "held_no_improvement_evidence",
                "claimed improvement not measured "
                f"({improvement.get('reason', 'verification_missing')}); "
                "re-propose with verification "
                "(behavior/performance/simplification) instead of "
                "adopting on the claim",
                extra={"test_result": _sanitize_test_result(test)})
    if record["status"] == "ready_to_adopt":
        if eva_running(profile):
            return {"id": proposal_id, "status": "ready_to_adopt",
                    "reason": "waiting_for_eva_stop_pre_start_adoption"}
        record = adopt_proposal(root, profile, source_root, proposal_id)
    return {"id": proposal_id, "status": record["status"],
            "reason": record.get("reason", ""),
            "generation": record.get("generation")}


def auto_cycle(root, profile, source_root, *, timeout=60):
    """One resident cycle: evaluate -> independent verdict -> adopt.

    The verdict is automatic but not EVA's claim: it is signed with
    the evaluator key only when the isolated copy passes compile-all,
    startup import, and the held-out probes compared with the
    pre-change baseline.  Fewer than MIN_PROBES probes means hold, not
    adopt; a held proposal is re-evaluated automatically in a later
    cycle once enough probes are provisioned, and ends as
    held_exhausted after MAX_HELD_CYCLES held cycles.
    Adoption lands only while EVA is stopped (pre-start), in
    proposal-time order; while EVA runs, a passing proposal waits at
    ready_to_adopt.  Every outcome is written back to EVA's profile
    record.  One proposal's failure never stops the next proposal.
    """
    root = _check_root(root, profile, source_root)
    provisioned = _provision_if_needed(root, profile, source_root)
    results = []
    for archived in archived_proposals(profile):
        proposal_id = archived.get("id")
        try:
            result = _auto_one(root, profile, source_root, archived,
                               timeout=timeout)
        except SystemExit as exc:
            # e.g. adoption refused because EVA is running, or the
            # verdict key is missing: hold this proposal, continue.
            try:
                state = _load_state(root, proposal_id) \
                    if HEX32.fullmatch(str(proposal_id or "")) else None
                result = _record_held(root, profile, archived, state,
                                      "held", str(exc)[:300])
            except Exception:
                result = {"id": proposal_id, "status": "held",
                          "reason": str(exc)[:300]}
        except Exception as exc:
            # Per-proposal isolation: record the failure on this
            # proposal (bounded, then held_exhausted) and move on.
            reason = (str(exc)[:200] if type(exc) is ValueError
                      and re.fullmatch(r"[a-z0-9_:/-]{1,80}",
                                       str(exc) or "")
                      else type(exc).__name__)
            result = {"id": proposal_id, "status": "error",
                      "reason": reason}
            try:
                if HEX32.fullmatch(str(proposal_id or "")):
                    state = _load_state(root, proposal_id) or {}
                    count = int(state.get("error_count") or 0) + 1
                    if count >= MAX_HELD_CYCLES:
                        result = _record_held(
                            root, profile, archived,
                            {**state, "error_count": count}, "held",
                            f"repeated operator error: {reason}")
                    else:
                        _save_state(root, {
                            **state, "proposal_id": proposal_id,
                            "target": archived.get("target"),
                            "error_count": count, "last_error": reason,
                            "last_error_at": datetime.now(
                                timezone.utc).isoformat()})
            except Exception:
                pass
        if result is not None:
            results.append(result)
    return {"provisioned": provisioned, "results": results,
            "eva_running": eva_running(profile)}

def watch(root, profile, source_root, *, interval=30, timeout=60,
          max_cycles=None, sleep=time.sleep, out=print):
    """Resident loop, same shape as the supply process.  A lock file
    keeps a second instance from racing the first."""
    root = _check_root(root, profile, source_root)
    root.mkdir(parents=True, exist_ok=True)
    lock = root / "auto.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        try:
            pid = int(lock.read_text(encoding="utf8").strip())
        except (OSError, ValueError):
            pid = 0
        if pid and _pid_alive(pid):
            raise SystemExit(
                f"self-rewrite auto already running (pid {pid})") from None
        lock.unlink(missing_ok=True)
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    cycles = 0
    try:
        os.write(fd, str(os.getpid()).encode())
        os.close(fd)
        while max_cycles is None or cycles < max_cycles:
            try:
                result = auto_cycle(root, profile, source_root,
                                    timeout=timeout)
            except Exception as exc:
                # One bad cycle must not kill the resident (the wrapper
                # would restart it into the same failure); log the
                # reason and keep cycling.
                result = {"status": "cycle_error",
                          "reason": f"{type(exc).__name__}: {exc}"[:300]}
            out(json.dumps(result, ensure_ascii=False))
            cycles += 1
            if max_cycles is None or cycles < max_cycles:
                sleep(interval)
    finally:
        lock.unlink(missing_ok=True)
    return {"cycles": cycles}


def rollback(root, profile, source_root, generation=None):
    _refuse_if_running(profile, "roll back a self-rewrite")
    gate = _gate(root, source_root)
    result = gate.rollback(generation)
    if result.get("status") == "rolled_back":
        for manifest in gate.generations():
            if manifest.get("generation") == result["generation"]:
                state = _load_state(root, manifest["proposal_id"]) \
                    if HEX32.fullmatch(str(manifest.get("proposal_id", ""))) \
                    else None
                if state:
                    state = {**state, "status": "rolled_back",
                             "generation": result["generation"]}
                    _save_state(root, state)
                    _writeback(profile, {
                        "id": manifest["proposal_id"],
                        "status": "rolled_back", "reason": "rolled_back",
                        "generation": result["generation"]}, state)
    return result


def verify_startup(root, profile, source_root):
    """Pre-start: adopt probe-passed proposals, then verify health,
    rolling back adopted generations until the tree boots."""
    _refuse_if_running(profile, "verify-startup with rollback")
    adopted = auto_cycle(root, profile, source_root)
    detail = self_rewrite.health_check_detail(source_root)
    if detail["passed"]:
        return {"status": "healthy", "rolled_back": [], "detail": detail,
                "auto": adopted}
    gate = _gate(root, source_root)
    result = gate.verify_startup(
        lambda tree: self_rewrite.health_check(tree))
    return {**result, "detail": detail, "auto": adopted}


def main(argv=None, *, input_fn=input, out=print):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True,
                        help="self-rewrite root, e.g. C:\\EVA-SelfRewrite "
                             "(outside repo and profile)")
    parser.add_argument("--profile", type=Path, required=True,
                        help="EVA profile dir holding eva.db")
    parser.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE,
                        help="eva package dir (default: this repo's)")
    sub = parser.add_subparsers(dest="command", required=True)
    provision_parser = sub.add_parser("provision")
    provision_parser.add_argument("--regenerate-probes", action="store_true",
                                  help="replace the probe set (old backed up)")
    sub.add_parser("list")
    for name in ("show", "evaluate", "adopt"):
        sub.add_parser(name).add_argument("proposal_id")
    verdict_parser = sub.add_parser("verdict")
    verdict_parser.add_argument("proposal_id")
    verdict_group = verdict_parser.add_mutually_exclusive_group(required=True)
    verdict_group.add_argument("--adopt", action="store_true")
    verdict_group.add_argument("--reject", action="store_true")
    verdict_parser.add_argument("--evaluator", required=True)
    verdict_parser.add_argument("--evidence-ref", default="")
    verdict_parser.add_argument("--note", default="")
    sub.add_parser("auto", help="one evaluate/verdict/adopt cycle")
    watch_parser = sub.add_parser("watch", help="resident auto cycle")
    watch_parser.add_argument("--interval", type=float, default=30)
    rollback_parser = sub.add_parser("rollback")
    rollback_parser.add_argument("--generation", default=None)
    sub.add_parser("verify-startup")
    args = parser.parse_args(argv)
    root = Path(args.root).resolve()
    profile = Path(args.profile).resolve()
    source_root = Path(args.source_root).resolve()
    if args.command == "provision":
        result = provision(root, profile, source_root,
                           regenerate_probes=args.regenerate_probes)
    elif args.command == "list":
        result = {"proposals": list_proposals(root, profile),
                  "eva_running": eva_running(profile)}
    elif args.command == "show":
        result = show_proposal(root, profile, source_root, args.proposal_id)
    elif args.command == "evaluate":
        result = evaluate_proposal(root, profile, source_root, args.proposal_id)
    elif args.command == "verdict":
        result = sign_verdict(
            root, profile, source_root, args.proposal_id,
            adopt=args.adopt, evaluator=args.evaluator,
            evidence_ref=args.evidence_ref or None, note=args.note,
            input_fn=input_fn, out=out)
    elif args.command == "adopt":
        result = adopt_proposal(root, profile, source_root, args.proposal_id)
    elif args.command == "auto":
        result = auto_cycle(root, profile, source_root)
    elif args.command == "watch":
        result = watch(root, profile, source_root,
                       interval=args.interval, out=out)
    elif args.command == "rollback":
        result = rollback(root, profile, source_root, args.generation)
    elif args.command == "verify-startup":
        result = verify_startup(root, profile, source_root)
        out(json.dumps(result, ensure_ascii=False, indent=2))
        return 0 if result["status"] in (
            "healthy", "recovered_by_rollback") else 1
    out(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
