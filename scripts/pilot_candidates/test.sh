#!/usr/bin/env bash
# 選定の再現性を確認する（使い捨ての DB）。本番には接続しない。使い方: bash scripts/pilot_candidates/test.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR=scripts/pilot_candidates
docker run --rm -v "$PWD:/app:ro" -w /app node:24-alpine node --test $DIR/select.test.mjs
cleanup() { docker rm -f pilot-db >/dev/null 2>&1 || true; }
trap cleanup EXIT; cleanup
docker run -d --name pilot-db -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
until docker exec pilot-db pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
db() { docker exec -i pilot-db psql -q -X --csv -U postgres -v ON_ERROR_STOP=1 "$@"; }
db < $DIR/fixtures.sql >/dev/null
extract() { { echo "begin;"; cat $DIR/extract.sql; echo "rollback;"; } | db -v as_of=2026-12-31 -v imp="000000000:7"; }
first="$(extract)"
[ "$first" = "$(extract)" ] || { echo "抽出が毎回違う"; exit 1; }
echo "$first" | grep -q '^maker,makera,,Maker A,,30,30,210,30,0,30,30,1$' || { echo "抽出が違う"; echo "$first"; exit 1; }
echo "extract ok"
# 作品 ID の対応: 先頭 9 桁はハイフンをまたぐ。2 件以上に当たる入力は数が出る
db -c "insert into videos (id) values ('11111111-2000-4000-8000-000000000001'), ('11111111-2000-4000-8000-000000000002'), ('11111111-3000-4000-8000-000000000001')" >/dev/null
matches="$(db -v imp="111111112:5 111111113:6 222222222:7" < $DIR/matches.sql)"
[ "$matches" = "input,impressions,matched,video_id
111111112,5,2,11111111-2000-4000-8000-000000000001
111111113,6,1,11111111-3000-4000-8000-000000000001
222222222,7,0," ] || { echo "対応の数が違う"; echo "$matches"; exit 1; }
echo "match ok"
