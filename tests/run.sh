#!/bin/bash
set -eu
cd "$(dirname "$0")/../.."
export QT_QPA_PLATFORM=offscreen
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD/eva-r21-growth.D8OH06/work/EVA:$PWD/eva-r21-growth.D8OH06/work/operator:$PWD/eva-parent-followthrough-merged/EVA/tests:$PWD/eva-parent-followthrough-merged/EVA:$PWD/eva-altinstall-rehearsal.zTK5As/deps:$PWD/eva-methods/regression-shards-gui/toolchain/site:$PWD/eva-preview-retained-receipt-lGRrNs/EVA/tests"
exec python3.12 -m pytest -q -o cache_dir=/tmp/eva-r21-pytest "$@"
