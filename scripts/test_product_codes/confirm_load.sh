#!/usr/bin/env bash
# confirm_product_codes/run.sh が、既定では書き込まず、APPLY=1 で candidate だけを official にすることを
# 使い捨ての DB で確認する。取得はしない（LIMIT=0 で、保存済みの結果を使う）。run.sh から呼ぶ。
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
TMP="$(mktemp -d)"
cleanup() { docker rm -f -v pc-confirm-db-$WT_ID >/dev/null 2>&1 || true; rm -rf "$TMP"; }
trap cleanup EXIT
docker rm -f -v pc-confirm-db-$WT_ID >/dev/null 2>&1 || true

docker run -d --name pc-confirm-db-$WT_ID -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
until docker exec pc-confirm-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
db() { docker exec -i pc-confirm-db-$WT_ID psql -q -t -A -U postgres -v ON_ERROR_STOP=1; }
for f in scripts/test_related_videos/fixtures.sql supabase/migrations/20261231100000_add_video_product_codes.sql \
  supabase/migrations/20261231110000_add_product_code_kind.sql; do
  db < "$f" >/dev/null
done

A=00000000-0000-4000-8000-000000000001  # 確認できた候補
B=00000000-0000-4000-8000-000000000011  # 確認のあとで値が変わった候補
C=00000000-0000-4000-8000-000000000012  # すでに official
db <<SQL
update videos set maker = 'ムーディーズ', source = 'FANZA';
insert into video_product_codes (video_id, code, source_external_id, rule, rules_version, dvd_content_id)
values ('$A','ABC-001','abc00001','r','v1','abc1'), ('$B','ABC-002','abc00002','r','v1','abc2'), ('$C','ABC-003','abc00003','r','v1','abc3');
update video_product_codes set kind = 'official', official_source_url = 'https://example.invalid/old', official_confirmed_at = '2026-01-01Z' where video_id = '$C';
SQL
result() { printf '{"video_id":"%s","code":"%s","external_id":"%s","status":"%s","url":"https://example.invalid/%s","checked_at":"2026-12-27T00:00:00.000Z"}\n' "$1" "$2" "$3" "$4" "$2"; }
{
  result "$A" ABC-001 abc00001 confirmed_cid
  result "$B" ABC-009 abc00002 confirmed_cid
  result "$C" ABC-003 abc00003 confirmed_cid
} > "$TMP/results.jsonl"

confirm() {
  DATA_DIR="$TMP" ENV_FILE=/dev/null LIMIT=0 CONFIRM_NETWORK=container:pc-confirm-db-$WT_ID \
    CONFIRM_PGURL='host=127.0.0.1 user=postgres password=test dbname=postgres' \
    bash scripts/confirm_product_codes/run.sh 2>/dev/null
}
rows() { echo "select string_agg(code || ' ' || kind || ' ' || coalesce(official_source_url, '-') || ' ' || coalesce((official_confirmed_at at time zone 'utc')::text, '-'), ', ' order by code) from video_product_codes" | db; }

before="$(rows)"
confirm >/dev/null
[ "$(rows)" = "$before" ] || { echo "既定で書き込んだ: $(rows)"; exit 1; }
[ "$(cut -f2 "$TMP/confirmed.tsv")" = "ABC-001" ] || { echo "対象が違う"; cat "$TMP/confirmed.tsv"; exit 1; }

[ "$(APPLY=1 confirm)" = 1 ] || { echo "更新件数が違う"; exit 1; }
expected="ABC-001 official https://example.invalid/ABC-001 2026-12-27 00:00:00, ABC-002 candidate - -, ABC-003 official https://example.invalid/old 2026-01-01 00:00:00"
[ "$(rows)" = "$expected" ] || { echo "反映が違う: $(rows)"; exit 1; }
[ "$(APPLY=1 confirm)" = 0 ] || { echo "再実行で更新された"; exit 1; }
echo "confirm ok"
