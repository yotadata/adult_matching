#!/usr/bin/env bash
# 投入する行の作成と、表への反映を確認する（使い捨ての DB）。run.sh から呼ぶ。
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
TMP="$(mktemp -d)"
cleanup() { docker rm -f -v pc-load-db-$WT_ID >/dev/null 2>&1 || true; rm -rf "$TMP"; }
trap cleanup EXIT
docker rm -f -v pc-load-db-$WT_ID >/dev/null 2>&1 || true

printf '%s\n%s' '["snos408","作品A"]' '["abc001","別の作品"]' > "$TMP/a.ndjson"
A=00000000-0000-4000-8000-000000000001
B=00000000-0000-4000-8000-000000000011
printf '%s\n' \
  "{\"id\":\"$A\",\"external_id\":\"snos00408\",\"title\":\"作品A\"}" \
  "{\"id\":\"$B\",\"external_id\":\"xyz00001\",\"title\":\"作品A\"}" |
  docker run --rm -i -v "$PWD/scripts:/scripts:ro" -v "$TMP:/data:ro" node:24-alpine \
    node /scripts/load_product_codes/export.mjs /data > "$TMP/rows.tsv"
expected="$(printf '%s\tSNOS-408\tsnos00408\tFANZA/none/5d-00\tv1\tsnos408' "$A")"
[ "$(cat "$TMP/rows.tsv")" = "$expected" ] || { echo "出力が違う"; cat "$TMP/rows.tsv"; exit 1; }

docker run -d --name pc-load-db-$WT_ID -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
until docker exec pc-load-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
db() { docker exec -i pc-load-db-$WT_ID psql -q -t -A -U postgres -v ON_ERROR_STOP=1; }
db < scripts/test_related_videos/fixtures.sql >/dev/null
db < supabase/migrations/20261231100000_add_video_product_codes.sql >/dev/null
db < supabase/migrations/20261231110000_add_product_code_kind.sql >/dev/null
# 照合できなくなった行（作品 B）は、反映で消える
echo "insert into video_product_codes values ('$B','XYZ-001','xyz00001','r','v1','xyz1')" | db
load() { bash scripts/load_product_codes/load_sql.sh "$1" | db >/dev/null; }
rows() { echo "select string_agg(code || ' ' || verified_at, ',') from video_product_codes" | db; }
load "$TMP/rows.tsv"
first="$(rows)"
[[ "$first" == "SNOS-408 "* && "$first" != *,* ]] || { echo "反映が違う: $first"; exit 1; }
load "$TMP/rows.tsv"
[ "$(rows)" = "$first" ] || { echo "同じ内容の再実行で変わった"; exit 1; }
: > "$TMP/empty.tsv"
if load "$TMP/empty.tsv" 2>/dev/null; then echo "空の入力が通った"; exit 1; fi
[ "$(rows)" = "$first" ] || { echo "空の入力で変わった"; exit 1; }
# 公式に確認した行は、同じ値の再投入で保たれ、値が変わると候補に戻る。照合結果になくても消えない
official="set kind = 'official', official_source_url = 'https://example.invalid/', official_confirmed_at = now()"
echo "update video_product_codes $official; insert into video_product_codes values ('$B','XYZ-001','xyz00001','r','v1','xyz1'); update video_product_codes $official where video_id = '$B'" | db
kinds() { echo "select string_agg(code || ' ' || kind, ',' order by code) from video_product_codes" | db; }
load "$TMP/rows.tsv"
[ "$(kinds)" = "SNOS-408 official,XYZ-001 official" ] || { echo "公式の行が保たれない: $(kinds)"; exit 1; }
sed 's/SNOS-408/SNOS-409/' "$TMP/rows.tsv" > "$TMP/changed.tsv"
load "$TMP/changed.tsv"
[ "$(kinds)" = "SNOS-409 candidate,XYZ-001 official" ] || { echo "値の変更で候補に戻らない: $(kinds)"; exit 1; }
echo "load ok"
