#!/usr/bin/env bash
# 全マイグレーションを使い捨ての DB に順に当てて、DB の関数を確認する。本番には接続しない。
# 使い方: bash scripts/test_migrations/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
# 番号が同じマイグレーションがあると、本番への適用が失敗する
duplicated=$(ls supabase/migrations/*.sql | sed 's|.*/||; s/_.*//' | sort | uniq -d)
[ -z "$duplicated" ] || { echo "FAILED: マイグレーションの番号が重複しています: $duplicated"; exit 1; }
cleanup() { docker rm -f -v mig-db-$WT_ID >/dev/null 2>&1 || true; docker rmi mig-db:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup
docker build -q -t mig-db:$WT_ID scripts/test_migrations >/dev/null
docker run -d --name mig-db-$WT_ID -e POSTGRES_PASSWORD=test mig-db:$WT_ID \
  -c shared_preload_libraries=pg_cron -c cron.database_name=postgres >/dev/null
until docker exec mig-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
for f in scripts/test_migrations/setup.sql supabase/migrations/*.sql scripts/test_migrations/assert.sql; do
  docker exec -i mig-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 < "$f" >/dev/null 2>/tmp/mig-$WT_ID.err \
    || { echo "FAILED: $f"; grep -A20 ERROR /tmp/mig-$WT_ID.err; exit 1; }
done
echo "migration assert ok"
