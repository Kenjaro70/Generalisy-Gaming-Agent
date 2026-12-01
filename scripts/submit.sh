#!/usr/bin/env bash
# Push the submission notebook to Kaggle, wait for its run, and submit that version.
#
#   scripts/submit.sh "what changed"          # push + run + submit (uses 1 daily submission)
#   scripts/submit.sh --push-only             # push + run, no submission
#   scripts/submit.sh --status                # list this competition's submissions
#
# Auth: a proxy that injects the Kaggle token for www.kaggle.com, or KAGGLE_API_TOKEN.
# (The kaggle CLI checks its token in the request body, which a header-injecting proxy
# cannot fill in, so this calls the same REST endpoints directly.)
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
COMP="generalist-gaming-agent"
API="https://www.kaggle.com/api/v1"
auth=()
[[ -n "${KAGGLE_API_TOKEN:-}" ]] && auth=(-H "Authorization: Bearer $KAGGLE_API_TOKEN")
rpc() { curl -fsS "${auth[@]}" -X POST -H "Content-Type: application/json" -d "$2" \
          "$API/competitions.CompetitionApiService/$1"; }

if [[ "${1:-}" == "--status" ]]; then
  rpc ListSubmissions "{\"competitionName\":\"$COMP\"}"; echo; exit
fi

python3 "$ROOT/scripts/build_notebook.py"
ID=$(python3 -c "import json;print(json.load(open('$ROOT/notebooks/submission/kernel-metadata.json'))['id'])")
OWNER=${ID%/*}; SLUG=${ID#*/}
[[ "$OWNER" == YOUR_KAGGLE_USERNAME ]] && { echo "set id in notebooks/submission/kernel-metadata.json"; exit 1; }

body=$(python3 - "$ROOT" <<'EOF'
import json, sys
root = sys.argv[1]
m = json.load(open(f"{root}/notebooks/submission/kernel-metadata.json"))
print(json.dumps({"slug": m["id"], "newTitle": m["title"],
                  "text": open(f"{root}/notebooks/submission/{m['code_file']}").read(),
                  "language": "python", "kernelType": "notebook", "isPrivate": m["is_private"],
                  "enableGpu": m["enable_gpu"], "enableInternet": m["enable_internet"],
                  "competitionDataSources": m["competition_sources"],
                  "datasetDataSources": m["dataset_sources"], "kernelDataSources": m["kernel_sources"],
                  "modelDataSources": m["model_sources"]}))
EOF
)
resp=$(curl -fsS "${auth[@]}" -X POST -H "Content-Type: application/json" --data-binary "$body" "$API/kernels/push")
echo "$resp"
VERSION=$(echo "$resp" | python3 -c "import json,sys;print(json.load(sys.stdin)['versionNumber'])")

echo "waiting for version $VERSION to run..."
while :; do
  s=$(curl -fsS "${auth[@]}" "$API/kernels/status?userName=$OWNER&kernelSlug=$SLUG")
  case "$s" in
    *'"status":"complete"'*) echo "run complete"; break ;;
    *'"status":"error"'*|*'"status":"cancel'*) echo "run failed: $s"; exit 1 ;;
  esac
  sleep 30
done

[[ "${1:-}" == "--push-only" ]] && exit
rpc CreateCodeSubmission "$(python3 -c "import json,sys;print(json.dumps({'competitionName':'$COMP','kernelOwner':'$OWNER','kernelSlug':'$SLUG','kernelVersion':$VERSION,'fileName':'submission.parquet','submissionDescription':sys.argv[1]}))" "${1:-notebook version $VERSION}")"
echo; echo "submitted version $VERSION; the score appears in about 6 hours (scripts/submit.sh --status)"
