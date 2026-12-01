#!/usr/bin/env bash
# One-time local setup: download the competition data, make the bundled Chromium
# runnable, build a Python venv, and install our local score readers.
#
#   scripts/setup.sh            # idempotent; re-run with FORCE=1 to re-download
#
# Kaggle auth: either a proxy that injects your token for www.kaggle.com (cloud
# sessions), or export KAGGLE_API_TOKEN (a "KGAT_..." token from kaggle.com/settings).
# You must have accepted the competition rules on Kaggle first.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data/gga"
VENV="$ROOT/.venv"
COMP="generalist-gaming-agent"

if [[ ! -f "$DATA/games.json" || "${FORCE:-0}" == 1 ]]; then
  rm -rf "$DATA" && mkdir -p "$DATA"
  echo "Downloading competition data..."
  auth=()
  [[ -n "${KAGGLE_API_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $KAGGLE_API_TOKEN")
  curl -fSL "${auth[@]}" -o "$DATA/data.zip" \
    "https://www.kaggle.com/api/v1/competitions/data/download-all/$COMP"
  (cd "$DATA" && unzip -q data.zip && rm data.zip)
fi

# unzip drops execute bits: restore them on the bundled browsers
find "$DATA/kit/browsers" -type f \( -name 'chrome*' -o -name '*.so*' -o -name 'ffmpeg*' \) -exec chmod +x {} +

if [[ ! -x "$VENV/bin/python" ]]; then
  echo "Creating venv (needs Python >= 3.11)..."
  python3 -m venv "$VENV"
fi
"$VENV/bin/pip" install -q "$DATA"/kit/wheels/{playwright,greenlet,pyee,typing_extensions}-*.whl \
  || "$VENV/bin/pip" install -q playwright==1.60.0
"$VENV/bin/pip" install -q fastapi uvicorn pillow numpy

# our score readers for the sample games (the dataset's readers are withheld)
cp "$ROOT"/local_readers/*.py "$DATA/gga/readers/"

echo "Setup done. Try: scripts/play.sh off_line 1"
