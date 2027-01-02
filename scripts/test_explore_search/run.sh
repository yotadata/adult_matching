#!/usr/bin/env bash
# /explore のキーワード検索が女優名・読み・別名に当たることと、本番規模の架空データで
# anon の statement_timeout（3 秒）に収まることを、使い捨て DB で確認する。本番には接続しない。
# 使い方: bash scripts/test_explore_search/run.sh（SCALE=0 で計測を省略）
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
DIR="$PWD/scripts/test_explore_search"
TARGET=supabase/migrations/20261231330000_explore_search_performer_names.sql
TEXTS=supabase/migrations/20261231340000_add_video_search_texts.sql
CODES=supabase/migrations/20270102000000_add_product_code_search.sql
cleanup() { docker rm -f -v es-db-$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT
cleanup

# 本番は小さいインスタンスなので、CPU とメモリを絞って測る
docker run -d --name es-db-$WT_ID --cpus 2 --memory 2g --shm-size 256m -e POSTGRES_PASSWORD=test pgvector/pgvector:pg17 >/dev/null
for _ in $(seq 60); do docker exec es-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1 && break; sleep 1; done
docker exec es-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null || { docker logs es-db-$WT_ID >&2; exit 1; }
psql_in() { docker exec -i es-db-$WT_ID psql -q -U postgres -v ON_ERROR_STOP=1 "$@"; }

psql_in < scripts/test_public_writes/setup.sql
for f in supabase/migrations/*.sql; do
  [[ "$f" < "$TARGET" ]] || break
  out=$(sed "/^create extension if not exists pg_cron;/d" "$f" | psql_in 2>&1) || { echo "failed: $f" >&2; echo "$out" >&2; exit 1; }
done
psql_in -c 'create database scale template postgres' -d template1 >/dev/null

psql_in < "$DIR/fixtures.sql" >/dev/null
# 適用前は女優名で当たらない（テストが違いを検出できることの確認）
if out=$(psql_in < "$DIR/assert.sql" 2>&1); then
  echo "適用前なのにテストが通った" >&2; exit 1
fi
echo "$out" | grep -m1 "NG name" >/dev/null || { echo "$out" >&2; exit 1; }
echo "before: 女優名では当たらない（期待どおり失敗）"
psql_in -1 < "$TARGET"
psql_in < "$DIR/assert.sql" >/dev/null
echo "after: ok"
# 検索用の表に切り替えても結果が同じで、作品の変更に追従する
psql_in -1 < "$TEXTS"
psql_in < "$DIR/assert.sql" >/dev/null
psql_in < "$DIR/assert_texts.sql" >/dev/null
echo "search texts: ok"
# 品番の検索と表示。これまでの検索結果も変わらない
psql_in -1 < "$CODES"
psql_in < "$DIR/assert.sql" >/dev/null
psql_in < "$DIR/assert_codes.sql" >/dev/null
echo "product codes: ok"

if [ "${SCALE:-1}" = 1 ]; then
  psql_in -d scale < "$DIR/scale.sql" >/dev/null
  echo "== 適用前"; psql_in -d scale < "$DIR/measure.sql"
  psql_in -d scale -1 < "$TARGET"
  echo "== 女優名の対応まで（適用前の比較用）"
  psql_in -d scale < "$DIR/measure.sql" 2>&1 | grep -E "^(ぬぬ|彼女|佐藤 ) .*offset=0|canceling" | cut -c1-120 | head -12 || true
  psql_in -d scale -1 < "$TEXTS"
  psql_in -d scale -1 < "$CODES"
  echo "== 適用後"
  out=$(psql_in -d scale < "$DIR/measure.sql" 2>&1)
  grep -E "offset=|経路" <<<"$out"
  echo "== 品番"; psql_in -d scale < "$DIR/measure_codes.sql"
  # 時間切れに限らず、失敗した呼び出しがあれば落とす。エラー文には巨大な SQL が付くので先頭だけ出す
  if grep -q "ERROR:" <<<"$out"; then grep -m3 "ERROR:" <<<"$out" >&2; exit 1; fi
  # 当たるはずの語が 0 件なら、速くても意味がない
  if grep -E "^(佐藤美咲0|さとうみさき|佐藤|花音|彼女) +offset=0 rows=0 " <<<"$out" >&2; then exit 1; fi
  # 重複した語は 1 つにまとめる。まとめないと ID の上限を超えて 0 件になる
  if grep -E "^花音 花音 .*offset=0 rows=0 " <<<"$out" >&2; then exit 1; fi
  # 広く当たる 2 語は合計が上限を超え、2 語目は女優を探さない（仕様どおりの 0 件）
  grep -qE "^花音 月乃 +offset=0 rows=0 " <<<"$out" || { echo "ID の合計の上限が効いていない" >&2; exit 1; }
fi
