#!/usr/bin/env bash
# 品番の変換規則を検証する。本番 DB は読み取りのみ。DMM 公式 API を 1 件ずつ呼ぶ（20 分程度まで）。
# 使い方: ENV_FILE=docker/env/prd.env bash scripts/verify_product_codes/run.sh > 結果.csv（追加の標本は SAMPLE_SQL=sample_deep.sql。40 分ほど）
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR="$PWD/scripts/verify_product_codes"
set -a; source "${ENV_FILE:-docker/env/prd.env}" >/dev/null 2>&1; set +a
export PGURL="host=${POOLER:-$SUPABASE_REGION.pooler.supabase.com} port=5432 user=postgres.$SUPABASE_PROJECT_REF dbname=postgres sslmode=require"
# 中断してもコンテナが残って出力を書き続けないように、名前を付けて消す
trap 'docker rm -f verify-codes-db verify-codes-api >/dev/null 2>&1 || true' EXIT INT TERM

{ echo "BEGIN TRANSACTION READ ONLY;"; echo "SET LOCAL statement_timeout='25s';"; cat "$DIR/${SAMPLE_SQL:-sample.sql}"; echo "ROLLBACK;"; } |
  docker run --rm -i --name verify-codes-db -e PGURL -e PGPASSWORD postgres:17 sh -c 'psql "$PGURL" -X -q -v ON_ERROR_STOP=1' |
  docker run --rm -i --name verify-codes-api -e FANZA_API_ID -e FANZA_API_AFFILIATE_ID -v "$DIR:/app:ro" node:24-alpine node /app/verify.mjs
