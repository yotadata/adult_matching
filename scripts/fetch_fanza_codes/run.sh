#!/usr/bin/env bash
# FANZA の作品ページからメーカー品番を取る。既定は 5 件を読むだけで、DB には書かない。
# 使い方: ENV_FILE=docker/env/prd.env [LIMIT=5] [APPLY=1] bash scripts/fetch_fanza_codes/run.sh
# 定期実行は .github/workflows/fanza-codes-daily.yml。
set -euo pipefail
cd "$(dirname "$0")/../.."
source scripts/lib/worktree.sh
if [ -z "${SUPABASE_URL:-}" ]; then set -a; source "${ENV_FILE:-docker/env/prd.env}" >/dev/null 2>&1; set +a; fi
: "${SUPABASE_URL:?}" "${SUPABASE_SERVICE_ROLE_KEY:?}"
IMG="fetch-fanza-codes:$WT_ID"
trap 'docker rmi "$IMG" >/dev/null 2>&1 || true' EXIT
docker build -q -t "$IMG" scripts/fetch_fanza_codes >/dev/null
docker run --rm --init --name "fetch-fanza-codes-$WT_ID" \
  -e SUPABASE_URL -e SUPABASE_SERVICE_ROLE_KEY -e APPLY -e LIMIT -e INTERVAL_MS "$IMG"
