#!/usr/bin/env bash
# WILL グループの候補の品番を、メーカー公式サイトの作品ページで確認する。
# 既定は DB に書き込まず、確認できた行をファイルに出すだけ。APPLY=1 のときだけ official にする（本番は承認を得てから）。
# 使い方: DATA_DIR=結果の保存先 ENV_FILE=docker/env/prd.env [LIMIT=200] [INTERVAL_MS=5000] [APPLY=1] \
#         bash scripts/confirm_product_codes/run.sh
# DATA_DIR に結果がある作品は取り直さない。LIMIT=0 は取得せず、保存済みの結果だけを使う。
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
: "${DATA_DIR:?確認結果の保存先を指定する}"
mkdir -p "$DATA_DIR"
DATA_DIR="$(cd "$DATA_DIR" && pwd)"
set -a; source "${ENV_FILE:-docker/env/prd.env}" >/dev/null 2>&1; set +a
# CONFIRM_PGURL と CONFIRM_NETWORK は、使い捨ての DB で試すときに使う
export PGURL="${CONFIRM_PGURL:-host=${POOLER:-$SUPABASE_REGION.pooler.supabase.com} port=5432 user=postgres.$SUPABASE_PROJECT_REF dbname=postgres sslmode=require}"
trap 'docker rm -f confirm-codes-db-$WT_ID confirm-codes-fetch-$WT_ID >/dev/null 2>&1 || true' EXIT INT TERM
db() { docker run --rm -i --name confirm-codes-db-$WT_ID --network "${CONFIRM_NETWORK:-bridge}" -e PGURL -e PGPASSWORD postgres:17 sh -c 'psql "$PGURL" -X -q -t -A -v ON_ERROR_STOP=1'; }

# 対象は candidate の行だけ。順番は ID のハッシュで固定し、メーカーが偏らないようにする
{
  echo "begin transaction read only;"
  echo "set local statement_timeout='120s';"
  echo "select json_build_object('video_id', c.video_id, 'code', c.code, 'external_id', c.source_external_id, 'title', v.title, 'maker', v.maker)
    from video_product_codes c join videos v on v.id = c.video_id
    where c.kind = 'candidate' and v.source = 'FANZA' order by md5(c.video_id::text);"
  echo "rollback;"
} | db > "$DATA_DIR/targets.ndjson"

OUT="$DATA_DIR/confirmed.tsv"
docker run --rm -i --name confirm-codes-fetch-$WT_ID -e LIMIT -e INTERVAL_MS \
  -v "$PWD/scripts:/scripts:ro" -v "$DATA_DIR:/data" \
  node:24-alpine node /scripts/confirm_product_codes/confirm.mjs /data < "$DATA_DIR/targets.ndjson" > "$OUT"
echo "official にできる行: $(wc -l < "$OUT" | tr -d ' ') 件（$OUT）" >&2

if [ "${APPLY:-}" != 1 ]; then
  echo "書き込んでいません。反映するには APPLY=1 を付ける" >&2
  exit 0
fi
bash scripts/confirm_product_codes/load_sql.sh "$OUT" | db
