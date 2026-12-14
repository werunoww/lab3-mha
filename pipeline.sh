#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p logs contracts
export PYTHONUNBUFFERED=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2
if [[ "${1:-}" == tui ]]; then
    # TUI требует псевдотерминал. После ответа закройте его через /exit.
    exec script -q -e -c 'python tools/pipeline.py tui' logs/pipeline_session.log
fi
python tools/pipeline.py "${1:-script}" 2>&1 | tee "logs/pipeline_session.log"
