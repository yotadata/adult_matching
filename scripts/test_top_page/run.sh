#!/usr/bin/env bash
# トップページに出す公開リストと人気作品を、全マイグレーションを当てた
# 使い捨て DB で確認する。本番には接続しない。
# 使い方: bash scripts/test_top_page/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_top_page"
cleanup() { docker rm -f -v top-db-$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker run -d --name top-db-$WT_ID --tmpfs /var/lib/postgresql/data -e POSTGRES_PASSWORD=test pgvector/pgvector:pg17 >/dev/null
for _ in $(seq 60); do docker exec top-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1 && break; sleep 1; done
docker exec top-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null || { docker logs top-db-$WT_ID >&2; exit 1; }
psql_db() { docker exec -i top-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 "$@"; }

psql_db < scripts/test_public_writes/setup.sql
for f in supabase/migrations/*.sql; do
  out=$(sed "/^create extension if not exists pg_cron;/d" "$f" | psql_db 2>&1) || { echo "failed: $f" >&2; echo "$out" >&2; exit 1; }
done
psql_db < "$DIR/fixtures.sql"
psql_db < "$DIR/assert.sql" >/dev/null
echo "top page: ok"
