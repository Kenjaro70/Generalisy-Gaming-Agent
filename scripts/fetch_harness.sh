#!/usr/bin/env bash
# Fetch only the harness files the unit tests import (gga.protocol and the game list)
# into data/gga, without the full 370 MB download. Used by CI; scripts/setup.sh is the
# full local setup.
#
# Auth: KAGGLE_API_TOKEN, or a proxy that injects the token for www.kaggle.com.
# The account must have accepted the competition rules.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DATA="$ROOT/data/gga"
URL="https://www.kaggle.com/api/v1/competitions/data/download/generalist-gaming-agent"
auth=()
[[ -n "${KAGGLE_API_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $KAGGLE_API_TOKEN")

mkdir -p "$DATA/gga"
for f in gga/__init__.py gga/protocol.py gga/lockstep.py games.json; do
  # subfolder paths must be sent with the slash encoded, or the API answers 404
  curl -fsSL "${auth[@]}" -o "$DATA/$f" "$URL/${f//\//%2F}"
  echo "fetched $f ($(wc -c < "$DATA/$f") bytes)"
done
