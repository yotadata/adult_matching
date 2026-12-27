#!/usr/bin/env bash
# 配信終了の記録と除外を、使い捨ての DB で確認する。本番には接続しない。
# 使い方: bash scripts/test_delisted/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
cleanup() { docker rm -f -v dl-db-$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup
docker run -d --name dl-db-$WT_ID -e POSTGRES_PASSWORD=test pgvector/pgvector:pg15 >/dev/null
until docker exec dl-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
for f in scripts/test_related_videos/fixtures.sql scripts/test_delisted/fixtures.sql \
  supabase/migrations/20261225090000_add_get_related_videos.sql \
  supabase/migrations/20261225140000_add_video_listing_order.sql \
  supabase/migrations/20260611200000_add_source_image_urls_to_all_feed_rpcs.sql \
  supabase/migrations/20260612240000_feed_rpcs_full_optimization.sql \
  supabase/migrations/20261223020000_explore_short_keyword_date_index.sql \
  supabase/migrations/20261231040000_add_delisted_videos.sql \
  supabase/migrations/20261231170000_fix_get_videos_feed_ambiguous_id.sql \
  scripts/test_delisted/assert.sql; do
  docker exec -i dl-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 < "$f" >/dev/null
done
echo "db assert ok"
