#!/usr/bin/env bash
# Play sample games locally with our agent and print scores.
#
#   scripts/play.sh [GAME|all] [MINUTES] [AGENT]
#   scripts/play.sh off_line 1                 # one game, one minute
#   scripts/play.sh all                        # all four sample games, full 10 minutes
#   scripts/play.sh all 2 data/gga/submission/agent.py   # the organizers' template
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data/gga"
GAME="${1:-all}"
MINUTES="${2:-}"
AGENT="$(realpath "${3:-$ROOT/agent/agent.py}")"

export PLAYWRIGHT_BROWSERS_PATH="$DATA/kit/browsers"
export GGA_HEADLESS="${GGA_HEADLESS:-1}"
cd "$DATA"

args=(--agent "$AGENT")
if [[ "$GAME" == all ]]; then args+=(--games all); else args+=(--game "$GAME"); fi
[[ -n "$MINUTES" ]] && args+=(--minutes "$MINUTES")

"$ROOT/.venv/bin/python" -m gga.runner "${args[@]}" 2>&1 | tee /tmp/gga_play.log
run="$(grep -o 'artifacts: [^ ]*' /tmp/gga_play.log | tail -1 | cut -d' ' -f2)"
[[ -n "$run" ]] && "$ROOT/.venv/bin/python" -m gga.scoring --run "$run"
