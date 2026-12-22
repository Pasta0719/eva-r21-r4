#!/bin/bash
# Executable developer gate, in scratch only. Never a ZIP release or real35B gate.
set -euo pipefail
cd "$(dirname "$0")/.."
name='eva-r21-growth.D8OH06/tests/test_research_standing_runtime.py'
case='test_scoped_research_needs_real_existing_approval_and_exact_protected_pin[mechanism-positive]'
case "${1:-all}" in
  cycle)   exec bash tests/run.sh -s "$name::$case";;
  methods) exec bash ../eva-r21-multi-draft/run-real.sh --integration;;
  all)     bash tests/run.sh -s "$name::$case"
           bash ../eva-r21-multi-draft/run-real.sh --integration
           bash ../eva-r21-multi-draft/run-real.sh --focused
           printf '%s\n' EVA_CLOUD_MECHANISM_WITNESSES_PASS_SCRIPTED_ONLY;;
  *)       printf '%s\n' 'usage: run-growth-mechanism-checks.sh [all|cycle|methods]' >&2; exit 64;;
esac
