#!/bin/bash
# Throws a deliberate, stage-specific failure while the cycle remains unproved.
# Disposable cloud fixture only, never an owner or installed WSL profile.
set -eu
cd "$(dirname "$0")/.."
export EVA_GROWTH_RELEASE_GATE=1
target='eva-r21-growth.D8OH06/tests/test_research_standing_runtime.py'
case='test_scoped_research_needs_real_existing_approval_and_exact_protected_pin[growth-release-gate]'
exec bash tests/run-guarded.sh growth-release-gate bash tests/run.sh -s "$target::$case"
