#!/usr/bin/env bash
# 女優×ジャンルのページを使い捨ての DB とアプリで確認する。使い方: bash scripts/test_performer_tags/run.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
D=scripts/test_performer_tags
L=scripts/test_video_listing
NET=performer-tags-$WT_ID
cleanup() { docker rm -f -v pt-db-$WT_ID pt-rest-$WT_ID pt-proxy-$WT_ID pt-app-$WT_ID >/dev/null 2>&1 || true; docker network rm "$NET" >/dev/null 2>&1 || true; docker rmi performer-tags-app:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT; cleanup
docker network create "$NET" >/dev/null
docker run -d --name pt-db-$WT_ID --network "$NET" --network-alias db -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
until docker exec pt-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
p() { docker exec -i pt-db-$WT_ID psql -q -X -U postgres -v ON_ERROR_STOP=1 "$@" >/dev/null; }
for f in $L/fixtures.sql $D/fixtures.sql supabase/migrations/20261225140000_add_video_listing_order.sql \
  supabase/migrations/20261231120000_add_catalog_entities.sql supabase/migrations/20261231310000_add_performer_tag_pages.sql \
  $D/data.sql $D/assert.sql; do
  p < "$f"
done
echo "db ok"

docker run -d --name pt-rest-$WT_ID --network "$NET" --network-alias rest -e PGRST_DB_URI=postgres://postgres:test@db:5432/postgres \
  -e PGRST_DB_SCHEMAS=public -e PGRST_DB_ANON_ROLE=anon postgrest/postgrest:v13.0.7 >/dev/null
docker run -d --name pt-proxy-$WT_ID --network "$NET" --network-alias proxy -v "$PWD/$L/Caddyfile:/etc/caddy/Caddyfile:ro" caddy:2.11.4-alpine >/dev/null
docker build -q -t performer-tags-app:$WT_ID -f $L/app.Dockerfile . >/dev/null
docker run -d --name pt-app-$WT_ID --network "$NET" --network-alias app performer-tags-app:$WT_ID >/dev/null
for _ in $(seq 60); do docker exec pt-app-$WT_ID curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done

fail=0
get() { docker exec pt-app-$WT_ID curl -s -w '\nHTTP %{http_code}' "http://localhost:3000$1"; }
expect() { # パス、期待する状態、含むはずの文字列
  body="$(get "$1")"; code="${body##*HTTP }"
  if [ "$code" = "$2" ] && { [ -z "${3:-}" ] || grep -qF -- "$3" <<<"$body"; }; then echo "ok   $1 $2 ${3:-}"; else echo "FAIL $1 $code (期待 $2 ${3:-})"; fail=1; fi
}
absent() { # パス、含まないはずの文字列
  if get "$1" | grep -qF -- "$2"; then echo "FAIL $1 に $2 がある"; fail=1; else echo "ok   $1 に $2 はない"; fi
}
P=20000000-0000-4000-8000-000000000001
B=/performers/$P/tags/10000000-0000-4000-8000-0000000000
FIVE=${B}14
FOUR=${B}13
MANY=${B}01
NOINDEX='<meta name="robots" content="noindex'
expect $FIVE 200 'テスト女優の「五本」作品一覧'
expect $FIVE 200 "<link rel=\"canonical\" href=\"https://www.seihekilab.com$FIVE\""
absent $FIVE "$NOINDEX"
expect $FIVE 200 'href="/series/aaaaaaaa-0000-4000-8000-000000000002"'
expect $FIVE 200 'href="/performers/20000000-0000-4000-8000-000000000004"'
expect $FIVE 200 'href="/performers/20000000-0000-4000-8000-000000000005/tags/10000000-0000-4000-8000-000000000014"'
expect $FOUR 200 "$NOINDEX"
expect ${B}15 200 "$NOINDEX"
expect $MANY 200 "$NOINDEX"
expect "$MANY?page=2" 200 "$NOINDEX"
expect "$MANY?page=1" 308
expect "$MANY?page=3" 404
expect ${B}11 404
expect ${B}10 404
expect ${B}99 404
expect /performers/$P/tags/x 404
expect /performers/20000000-0000-4000-8000-000000000003/tags/10000000-0000-4000-8000-000000000014 308
# 女優ページからのリンク。検索に出さない組み合わせは nofollow
body="$(get /performers/$P)"
grep -qE "<a[^>]*href=\"$FIVE\"" <<<"$body" && ! grep -qE "<a[^>]*rel=\"nofollow\"[^>]*href=\"$FIVE\"" <<<"$body" && echo "ok   5 本は普通のリンク" || { echo "FAIL 5 本のリンク"; fail=1; }
grep -qE "<a[^>]*rel=\"nofollow\"[^>]*href=\"$FOUR\"|<a[^>]*href=\"$FOUR\"[^>]*rel=\"nofollow\"" <<<"$body" && echo "ok   4 本は nofollow" || { echo "FAIL 4 本の nofollow"; fail=1; }
# DB に届かないときは、404 ではなく 5xx
docker rm -f -v pt-rest-$WT_ID >/dev/null
body="$(get ${B}12)"; code="${body##*HTTP }"
case "$code" in 5??) echo "ok   DB 停止時は $code" ;; *) echo "FAIL DB 停止時に $code"; fail=1 ;; esac
exit $fail
