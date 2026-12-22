#!/bin/bash
# Validate exclusivity, failed exit persistence and interruption classification
# in a fresh temporary test directory, never in the real development profile.
set -eu
s="$(cd "$(dirname "$0")" && pwd -P)"
d="$(mktemp -d)"
trap 'rm -rf "$d"' EXIT
mkdir "$d/tests"
cp "$s/run-guarded.sh" "$d/tests/"
g="$d/tests/run-guarded.sh"
"$g" passed bash -c 'echo completed-check' >/dev/null
"$g" status | grep -q '"recorded_status": "exited_success"'
r=0
"$g" failed bash -c 'echo simulated-check-failure; exit 17' >/dev/null || r=$?
[[ $r == 17 ]]
"$g" status | grep -q '"recorded_status": "exited_nonzero"'
"$g" interrupt bash -c 'kill -KILL "$PPID"; sleep 0.5' >/dev/null 2>&1 &
p=$!
for _ in {1..20}; do
    [[ "$("$g" status)" == *'"step": "interrupt"'* ]] && break
    sleep .03
done
r=0
"$g" duplicate true >/dev/null 2>&1 || r=$?
[[ $r == 75 ]]
wait "$p" 2>/dev/null || :
for _ in {1..25}; do
    state="$("$g" status)"
    if [[ "$state" == lease=idle* ]]; then break; fi
    sleep .03
done
[[ "$state" == lease=idle* && "$state" == *'"recorded_status": "running"'* ]]
"$g" recovered true >/dev/null
echo 'RECOVERY_GUARD_PASS'
