#!/usr/bin/env bash
# 「似ている人」が公開リストだけから計算されることを、全マイグレーションを当てた
# 使い捨て DB で確認する。本番には接続しない。
# 使い方: bash scripts/test_similar_curators/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_similar_curators"
cleanup() { docker rm -f -v sc-db-$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker run -d --name sc-db-$WT_ID --tmpfs /var/lib/postgresql/data -e POSTGRES_PASSWORD=test pgvector/pgvector:pg17 >/dev/null
for _ in $(seq 60); do docker exec sc-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1 && break; sleep 1; done
docker exec sc-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null || { docker logs sc-db-$WT_ID >&2; exit 1; }
psql_db() { docker exec -i sc-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 "$@"; }

psql_db < scripts/test_public_writes/setup.sql
for f in supabase/migrations/*.sql; do
  out=$(sed "/^create extension if not exists pg_cron;/d" "$f" | psql_db 2>&1) || { echo "failed: $f" >&2; echo "$out" >&2; exit 1; }
done
psql_db < "$DIR/fixtures.sql"
psql_db < "$DIR/assert.sql" >/dev/null
echo "similar curators: ok"
