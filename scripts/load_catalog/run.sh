#!/usr/bin/env bash
# 選定した公開対象を catalog_entities に入れる。既定は SQL を表示するだけで、本番には書き込まない。
# 使い方: SELECTED=docs/seo/pilot/runs/<基準日>/selected.csv [PUBLISH=1] [APPLY=1 ENV_FILE=docker/env/prd.env] bash scripts/load_catalog/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${SELECTED:?selected.csv を指定する}"
SQL="$(docker run --rm -v "$PWD:/app:ro" -w /app node:24-alpine node scripts/load_catalog/sql.mjs "$SELECTED" ${PUBLISH:+--publish})"
[ "${APPLY:-}" = 1 ] || { printf '%s\n' "$SQL"; echo "-- APPLY=1 を付けたときだけ書き込む" >&2; exit 0; }
set -a; source "${ENV_FILE:?}" >/dev/null 2>&1; set +a
export PGURL="host=${POOLER:-$SUPABASE_REGION.pooler.supabase.com} port=5432 user=postgres.$SUPABASE_PROJECT_REF dbname=postgres sslmode=require"
printf '%s\n' "$SQL" | docker run --rm -i -e PGURL -e PGPASSWORD postgres:17 sh -c 'psql "$PGURL" -X -v ON_ERROR_STOP=1'
