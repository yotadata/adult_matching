#!/usr/bin/env bash
# video_identifiers に、今ある番号を入れる。既定は件数を数えるだけで、APPLY=1 のときだけ書き込む（本番は承認を得てから）。
# 使い方: ENV_FILE=docker/env/prd.env RESULTS=公式サイトの確認結果.jsonl [APPLY=1] [PAUSE=0.5] \
#         bash scripts/load_video_identifiers/run.sh
# 何度実行しても同じ行は増えない。先にマイグレーションを適用しておく。
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
: "${RESULTS:?公式サイトの確認結果（results.jsonl）を指定する}"
[ -f "$RESULTS" ] || { echo "ファイルがない: $RESULTS" >&2; exit 1; }
RESULTS="$(cd "$(dirname "$RESULTS")" && pwd)/$(basename "$RESULTS")"
cd "$ROOT"
. scripts/lib/worktree.sh
PAUSE="${PAUSE:-0.5}"
[[ "$PAUSE" =~ ^[0-9]+(\.[0-9]+)?$ ]] || { echo "PAUSE は秒数" >&2; exit 1; }

# LOAD_PGURL と LOAD_NETWORK は、使い捨ての DB で試すときに使う
if [ -z "${LOAD_PGURL:-}" ]; then
  set -a; source "${ENV_FILE:-docker/env/prd.env}" >/dev/null 2>&1; set +a
  LOAD_PGURL="host=${POOLER:-$SUPABASE_REGION.pooler.supabase.com} port=5432 user=postgres.$SUPABASE_PROJECT_REF dbname=postgres sslmode=require"
fi
export PGURL="$LOAD_PGURL"
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"; docker rm -f "load-identifiers-db-$WT_ID" "load-identifiers-parse-$WT_ID" >/dev/null 2>&1 || true' EXIT
db() { docker run --rm -i --init --name "load-identifiers-db-$WT_ID" --network "${LOAD_NETWORK:-bridge}" -e PGURL -e PGPASSWORD postgres:17 sh -c 'psql "$PGURL" -X -q -v ON_ERROR_STOP=1'; }

docker run --rm -i --init --network none --name "load-identifiers-parse-$WT_ID" -v "$ROOT/scripts/load_video_identifiers:/app:ro" \
  node:24-alpine node /app/official.mjs < "$RESULTS" > "$WORK/official.tsv"
echo "公式サイトの確認結果（突き合わせ前）: $(wc -l < "$WORK/official.tsv" | tr -d ' ') 行"

# videos の 1 行から、配信品番と（MGS は）販売店の品番を作る
# 「----」のような仮の値は入れない。MGS の maker_code は、品番欄がないページでは取り込み時に商品 ID が入っていて、区別できない
ROWS="select v.id as video_id, x.id_type, x.value, x.source
  from public.videos v
  cross join lateral (values
    ('delivery', case when v.source = 'mgs' then regexp_replace(v.external_id, '^mgs_', '') else v.external_id end,
                 case when v.source = 'mgs' then 'mgs' else 'fanza_api' end),
    ('retailer', case when v.source = 'mgs' then v.maker_code end, 'mgs')
  ) x(id_type, value, source)
  where v.source in ('FANZA', 'FANZA_AMATEUR', 'mgs') and x.value ~ '[0-9A-Za-z]'"

if [ "${APPLY:-}" != 1 ]; then
  db <<SQL
begin transaction read only;
set local statement_timeout = '120s';
select id_type, source, count(*) from ($ROWS) r group by 1, 2 order by 1, 2;
rollback;
SQL
  echo "書き込んでいません。反映するには APPLY=1 を付ける"
  exit 0
fi

# 作品 ID の先頭 2 文字で 256 回に分け、1 回ごとに確定して間をあける（Disk IO を抑える）
{
  echo "set statement_timeout = '120s';"
  for i in $(seq 0 255); do
    p=$(printf '%02x' "$i")
    echo "insert into public.video_identifiers (video_id, id_type, value, source)
      $ROWS and v.id between '${p}000000-0000-0000-0000-000000000000' and '${p}ffffff-ffff-ffff-ffff-ffffffffffff'
      on conflict do nothing;"
    echo "\\o /dev/null"
    echo "select pg_sleep($PAUSE);"
    echo "\\o"
  done
  cat <<'SQL'
begin;
create temp table stg (
  video_id uuid not null, external_id text not null, edition text, value text not null,
  url text not null, checked_at timestamptz not null
) on commit drop;
copy stg from stdin;
SQL
  cat "$WORK/official.tsv"
  cat <<'SQL'
\.
-- 作品が消えたか、配信品番が変わった行は入れない
insert into public.video_identifiers (video_id, id_type, value, edition, source, source_url, checked_at)
select s.video_id, 'maker', s.value, s.edition, 'maker_official', s.url, s.checked_at
from stg s join public.videos v on v.id = s.video_id and v.external_id = s.external_id and v.source = 'FANZA'
on conflict do nothing;
commit;
select id_type, source, coalesce(edition, '-') as edition, count(*) from public.video_identifiers group by 1, 2, 3 order by 1, 2, 3;
SQL
} | db
