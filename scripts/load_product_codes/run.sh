#!/usr/bin/env bash
# DVD 通販の一覧で確認できた品番を video_product_codes に投入する。
# 既定は書き込まずに、投入する内容をファイルに出すだけ。APPLY=1 のときだけ DB に書き込む（本番は承認を得てから）。
# 使い方: DATA_DIR=DVD 一覧の保存先 ENV_FILE=docker/env/prd.env [APPLY=1] bash scripts/load_product_codes/run.sh
# DATA_DIR に保存済みの範囲は取り直さない。新作を反映するときは、空の DATA_DIR を指定する。
set -euo pipefail
cd "$(dirname "$0")/../.."
: "${DATA_DIR:?DVD 一覧の保存先を指定する}"
mkdir -p "$DATA_DIR"
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
set -a; source "${ENV_FILE:-docker/env/prd.env}" >/dev/null 2>&1; set +a
export PGURL="host=${POOLER:-$SUPABASE_REGION.pooler.supabase.com} port=5432 user=postgres.$SUPABASE_PROJECT_REF dbname=postgres sslmode=require"
trap 'docker rm -f load-codes-fetch load-codes-db load-codes-export >/dev/null 2>&1 || true' EXIT INT TERM
db() { docker run --rm -i --name load-codes-db -e PGURL -e PGPASSWORD postgres:17 sh -c 'psql "$PGURL" -X -q -t -A -v ON_ERROR_STOP=1'; }

docker run --rm --name load-codes-fetch -e FANZA_API_ID -e FANZA_API_AFFILIATE_ID \
  -v "$PWD/scripts/verify_product_codes:/app:ro" -v "$DATA_DIR:/data" node:24-alpine node /app/fetch_dvd.mjs >&2

SQL="select json_build_object('id', id, 'external_id', external_id, 'title', title) from videos where source = 'FANZA'"
OUT="$DATA_DIR/product_codes.tsv"
{ echo "begin transaction read only;"; echo "set local statement_timeout='120s';"; echo "$SQL;"; echo "rollback;"; } | db |
  docker run --rm -i --name load-codes-export -v "$PWD/scripts:/scripts:ro" -v "$DATA_DIR:/data:ro" \
    node:24-alpine node /scripts/load_product_codes/export.mjs /data > "$OUT"
echo "投入対象: $(wc -l < "$OUT" | tr -d ' ') 件（$OUT）" >&2

if [ "${APPLY:-}" != 1 ]; then
  echo "書き込んでいません。投入するには APPLY=1 を付ける" >&2
  exit 0
fi
bash scripts/load_product_codes/load_sql.sh "$OUT" | db
