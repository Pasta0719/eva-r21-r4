#!/bin/bash
# Development workspace only. Do not invoke a protected evaluator or an owner profile.
set -eu
umask 077
root="$(cd "$(dirname "$0")/.." && pwd -P)"
state="$root/.recovery"
mkdir -p "$state"
exec 9>"$state/worktree.lock"
if [[ ${1:-} == status && $# == 1 ]]; then
    if flock -n -x 9; then lock=idle; else lock=executing; fi
    printf 'lease=%s\n' "$lock"
    if [[ -f "$state/latest.json" ]]; then cat "$state/latest.json"; fi
    printf '\n'
    exit 0
fi
if [[ $# -lt 2 || ! $1 =~ ^[a-z][a-z0-9-]{0,63}$ ]]; then
    echo 'usage: run-guarded.sh status | milestone command [arguments...]' >&2
    exit 64
fi
if ! flock -n -x 9; then
    echo 'another guarded workspace operation owns the lease' >&2
    exit 75
fi
step="$1"; shift
run_id="$(date -u +%Y%m%dT%H%M%SZ)-$$"
log="$state/$step-$run_id.log"
record() {
    python3 - "$state" "$step" "$run_id" "$1" "$2" "${log##*/}" <<'PY'
import datetime
import json
import os
import sys
import tempfile

root, step, run, status, code, log = sys.argv[1:]
value = {"step": step, "run": run, "recorded_status": status,
         "exit": int(code) if code else None, "log": log,
         "recorded_at": datetime.datetime.now(datetime.timezone.utc).isoformat()}
for name in (f"{step}-{run}.json", "latest.json"):
    with tempfile.NamedTemporaryFile(dir=root, mode="w", delete=False) as stream:
        json.dump(value, stream, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(stream.name, os.path.join(root, name))
fd = os.open(root, os.O_RDONLY | os.O_DIRECTORY)
try:
    os.fsync(fd)
finally:
    os.close(fd)
PY
}
record running ""
printf 'run=%s\n' "$run_id"
rc=0
"$@" >"$log" 2>&1 || rc=$?
# A command completion record must not outlive evidence buffered in its log.
python3 -c 'import os,sys; f=open(sys.argv[1],"rb"); os.fsync(f.fileno())' "$log"
if [[ $rc == 0 ]]; then
    record exited_success 0
else
    record exited_nonzero "$rc"
fi
tail -12 "$log"
exit "$rc"
