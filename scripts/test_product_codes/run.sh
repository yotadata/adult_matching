#!/usr/bin/env bash
# 品番の表（使い捨ての DB）と表示の条件を確認する。本番には接続しない。
# 使い方: bash scripts/test_product_codes/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
cleanup() { docker rm -f -v pc-db-$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup
docker run -d --name pc-db-$WT_ID -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
until docker exec pc-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
for f in scripts/test_related_videos/fixtures.sql \
  supabase/migrations/20261231100000_add_video_product_codes.sql \
  supabase/migrations/20261231110000_add_product_code_kind.sql \
  scripts/test_product_codes/assert.sql; do
  docker exec -i pc-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 < "$f" >/dev/null
done
echo "db assert ok"
docker run --rm -v "$PWD:/app:ro" -w /app node:24-alpine node --test scripts/test_product_codes/productCode.test.mjs scripts/test_product_codes/confirm.test.mjs scripts/test_product_codes/videoSeo.test.mjs
bash scripts/test_product_codes/load.sh
bash scripts/test_product_codes/confirm_load.sh
