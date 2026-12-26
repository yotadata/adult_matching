#!/usr/bin/env bash
# DVD 通販と突き合わせて、品番を確認できる作品の数を出す。本番 DB は読み取りのみ。一覧の取得は数時間かかる（再開できる）。
# 使い方: DATA_DIR=保存先 ENV_FILE=docker/env/prd.env bash scripts/verify_product_codes/coverage.sh > 結果.csv
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR="$PWD/scripts/verify_product_codes"
: "${DATA_DIR:?DVD 一覧の保存先を指定する}"
mkdir -p "$DATA_DIR"
set -a; source "${ENV_FILE:-docker/env/prd.env}" >/dev/null 2>&1; set +a
export PGURL="host=${POOLER:-$SUPABASE_REGION.pooler.supabase.com} port=5432 user=postgres.$SUPABASE_PROJECT_REF dbname=postgres sslmode=require"
trap 'docker rm -f verify-codes-fetch verify-codes-db verify-codes-match >/dev/null 2>&1 || true' EXIT INT TERM

docker run --rm --name verify-codes-fetch -e FANZA_API_ID -e FANZA_API_AFFILIATE_ID -v "$DIR:/app:ro" -v "$DATA_DIR:/data" \
  node:24-alpine node /app/fetch_dvd.mjs >&2

SQL="select json_build_object('external_id', external_id, 'title', title) from videos where source = 'FANZA'"
{ echo "BEGIN TRANSACTION READ ONLY;"; echo "SET LOCAL statement_timeout='120s';"; echo "$SQL;"; echo "ROLLBACK;"; } |
  docker run --rm -i --name verify-codes-db -e PGURL -e PGPASSWORD postgres:17 sh -c 'psql "$PGURL" -X -q -t -A -v ON_ERROR_STOP=1' |
  docker run --rm -i --name verify-codes-match -v "$DIR:/app:ro" -v "$DATA_DIR:/data:ro" node:24-alpine node /app/match.mjs
