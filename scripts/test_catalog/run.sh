#!/usr/bin/env bash
# メーカー・シリーズのテーブル、集計、投入を使い捨ての DB で確認する。使い方: bash scripts/test_catalog/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
TMP="$(mktemp -d)"
cleanup() { docker rm -f catalog-db >/dev/null 2>&1 || true; rm -rf "$TMP"; }
trap cleanup EXIT
docker rm -f catalog-db >/dev/null 2>&1 || true
docker run -d --name catalog-db -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
until docker exec catalog-db pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
db() { docker exec -i catalog-db psql -q -X -U postgres -v ON_ERROR_STOP=1; }
for f in scripts/test_catalog/fixtures.sql supabase/migrations/20261231120000_add_catalog_entities.sql; do db < "$f" >/dev/null; done
printf '%s\n' 'kind,publication,name,key,maker_key' 'maker,approved,Maker A,makera,' 'series,approved,シリーズ,シリーズ,makera' > "$TMP/selected.csv"
sql() { docker run --rm -v "$PWD/scripts:/scripts:ro" -v "$TMP:/data:ro" node:24-alpine node /scripts/load_catalog/sql.mjs "/data/$1"; }
sql selected.csv | db >/dev/null
db < scripts/test_catalog/assert.sql >/dev/null
printf '%s\n' 'kind,publication,name,key,maker_key' 'maker,unreviewed,X,x,' > "$TMP/bad.csv"
if sql bad.csv >/dev/null 2>&1; then echo "未承認が通った"; exit 1; fi
echo "catalog ok"
