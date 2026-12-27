#!/usr/bin/env bash
# メーカー・シリーズの自動公開と集計を使い捨ての DB で確認する。使い方: bash scripts/test_catalog/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
cleanup() { docker rm -f catalog-db >/dev/null 2>&1 || true; }
trap cleanup EXIT; cleanup
docker run -d --name catalog-db -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
until docker exec catalog-db pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
for f in scripts/test_catalog/fixtures.sql supabase/migrations/20261231120000_add_catalog_entities.sql \
  supabase/migrations/20261231130000_auto_publish_catalog.sql scripts/test_catalog/assert.sql; do
  docker exec -i catalog-db psql -q -X -U postgres -v ON_ERROR_STOP=1 < "$f" >/dev/null
done
echo "catalog ok"
