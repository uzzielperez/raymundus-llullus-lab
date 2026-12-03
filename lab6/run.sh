#!/usr/bin/env bash
# Live demo runner: vibe -> skill -> agent -> harness -> langgraph -> LLM swap.
# Usage:  ./run.sh            # all stages
#         ./run.sh 0 1 2 3 4  # just these stages (one per narration beat)
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
PY="${PYTHON:-python3}"
exec "$PY" "$HERE/demo.py" "$@"
