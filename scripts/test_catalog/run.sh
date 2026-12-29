#!/usr/bin/env bash
# メーカー・シリーズの自動公開と集計を使い捨ての DB で確認する。使い方: bash scripts/test_catalog/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
cleanup() { docker rm -f -v catalog-db-$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT; cleanup
docker run -d --name catalog-db-$WT_ID -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
until docker exec catalog-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
for f in scripts/test_catalog/fixtures.sql supabase/migrations/20261231120000_add_catalog_entities.sql \
  supabase/migrations/20261231150000_auto_publish_catalog.sql supabase/migrations/20261231190000_add_catalog_cover.sql supabase/migrations/20261231290000_lower_catalog_threshold.sql \
  scripts/test_catalog/assert.sql; do
  docker exec -i catalog-db-$WT_ID psql -q -X -U postgres -v ON_ERROR_STOP=1 < "$f" >/dev/null
done
echo "catalog ok"
