#!/usr/bin/env bash
# パイロット候補を CSV で出す。本番 DB は読み取りのみ。
# 使い方: ENV_FILE=docker/env/prd.env bash scripts/pilot_candidates/run.sh > 候補.csv
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR="$PWD/scripts/pilot_candidates"
set -a; source "${ENV_FILE:-docker/env/prd.env}" >/dev/null 2>&1; set +a
export PGURL="host=${POOLER:-$SUPABASE_REGION.pooler.supabase.com} port=5432 user=postgres.$SUPABASE_PROJECT_REF dbname=postgres sslmode=require"
export IMP="$(grep -v '^#' "$DIR/impressions.txt" | tr '\n' ' ' | sed 's/ *$//')"
{ echo "BEGIN TRANSACTION READ ONLY;"; echo "SET LOCAL statement_timeout='120s';"; cat "$DIR/candidates.sql"; echo "ROLLBACK;"; } |
  docker run --rm -i -e PGURL -e PGPASSWORD -e IMP postgres:17 sh -c 'psql "$PGURL" -X -q --csv -v ON_ERROR_STOP=1 -v imp="$IMP"'
