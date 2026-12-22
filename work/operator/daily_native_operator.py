"""Operator-only WSL dispatch of an already independently reserved assessment."""
import os
from pathlib import Path
import stat
import sys
import time


def main():
    from daily_native_check import (_lock, _probe, _read_config, _storage, ROOT,
                                    launch_assessment)
    from wsl_preview import _bootstrap, _idle, _trusted_path

    try:
        if os.getuid() != 0 or os.geteuid() != 0:
            raise PermissionError("daily_native_root_required")
        kernel = os.uname().release.lower()
        if "microsoft" not in kernel or "wsl2" not in kernel:
            raise PermissionError("daily_native_wsl_required")
        cfg = _read_config()
        _bootstrap(cfg)
        from eva.learning.preview_operator_host import _native_users
        from eva.learning.daily_operator_pipe import serve
        from eva.learning.daily_nomination_transfer import LIMIT, decode
        from eva.learning.daily_protected_receipt import COORDS
        from daily_assessment_channel import Phase
        from daily_assessment_reservation import _unique
        import json

        if not _native_users():
            raise PermissionError("daily_native_unmapped_wsl_required")
        with _lock():
            stamp = _storage(cfg)
            warm = _probe(cfg)
            slot = ROOT / "dispatch"
            _trusted_path(slot, directory=True)
            if slot.lstat().st_gid != cfg["evaluator_gid"] or stat.S_IMODE(slot.lstat().st_mode) != 0o710:
                raise PermissionError("daily_native_bad_dispatch")

            def bounded(path, limit, private=False):
                _trusted_path(path)
                if private and stat.S_IMODE(path.lstat().st_mode) != 0o400:
                    raise PermissionError("daily_native_bad_trust_pin")
                with path.open("rb") as source:
                    value = source.read(limit+1)
                if not 0 < len(value) <= limit:
                    raise ValueError("daily_native_bad_input_size")
                return value

            def assess(nomination, stopped):
                request = decode(nomination)["request"]
                if (nomination != bounded(slot / "nomination.json", LIMIT)
                        or not _idle(cfg["learner_uid"]) or _storage(cfg) != stamp):
                    raise PermissionError("daily_native_candidate_not_reserved")
                for name in ("reviewer-public.bin", "verdict-public.bin"):
                    if bounded(ROOT / "trust" / name, 32, private=True) != bounded(slot / name, 32):
                        raise PermissionError("daily_native_independent_pin_mismatch")
                actual = json.loads(bounded(slot / "assignment.json", 262144), object_pairs_hook=_unique)
                if actual["learner_uid"] != cfg["learner_uid"]:
                    raise PermissionError("daily_native_wrong_learner_role")
                def live():
                    return _idle(cfg["learner_uid"]) and _storage(cfg) == stamp and stopped()
                phase = Phase(request, {k: actual["binding"][k] for k in COORDS},
                              bounded(ROOT / "trust" / "verdict-public.bin", 32, private=True),
                              live, lambda: int(time.time()))
                return launch_assessment(warm, phase, input_slot=slot,
                                         retention=ROOT / "retention", deadline=240)
            serve(sys.stdin.buffer, sys.stdout.buffer, assess)
    except Exception:
        # Do not expose private paths, input values, or traceback to Windows.
        print("EVA_DAILY_NATIVE_ASSESSMENT_REFUSED", file=sys.stderr)
        return 2
    return 0
