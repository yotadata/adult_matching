#!/usr/bin/env bash
# anon / authenticated の不要な書き込みが閉じていることを、全マイグレーションを当てた
# 使い捨て DB で確認する。本番には接続しない。
# 使い方: bash scripts/test_public_writes/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_public_writes"
TARGET=supabase/migrations/20261227000000_restrict_public_writes.sql
cleanup() { docker rm -f -v pw-db-$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

docker run -d --name pw-db-$WT_ID --tmpfs /var/lib/postgresql/data -e POSTGRES_PASSWORD=test pgvector/pgvector:pg17 >/dev/null
for _ in $(seq 60); do docker exec pw-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1 && break; sleep 1; done
docker exec pw-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null || { docker logs pw-db-$WT_ID >&2; exit 1; }
psql_db() { docker exec -i pw-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 "$@"; }

psql_db < "$DIR/setup.sql"
for f in supabase/migrations/*.sql; do
  [ "$f" = "$TARGET" ] && break
  out=$(sed "/^create extension if not exists pg_cron;/d" "$f" | psql_db 2>&1) || { echo "failed: $f" >&2; echo "$out" >&2; exit 1; }
done
psql_db < "$DIR/fixtures.sql"

# 適用前は書き込めてしまう（テストが穴を検出できることの確認）
if out=$(psql_db < "$DIR/assert.sql" 2>&1); then
  echo "適用前なのにテストが通った" >&2; exit 1
fi
echo "$out" | grep -m1 "書き込めてしまった" || { echo "$out" >&2; exit 1; }
echo "before: 書き込める（期待どおり失敗）"

# 2 回当てても壊れないことも確認する
psql_db < "$TARGET"
psql_db < "$TARGET"
psql_db < "$DIR/assert.sql" >/dev/null
echo "after: ok"

# 後続: 集計関数の実行権限と、新しいテーブルの既定の権限
for f in supabase/migrations/*.sql; do
  [[ "$f" > "$TARGET" ]] || continue
  sed "/^create extension if not exists pg_cron;/d" "$f" | psql_db >/dev/null
done
psql_db < "$DIR/assert_defaults.sql" >/dev/null
echo "defaults: ok"
