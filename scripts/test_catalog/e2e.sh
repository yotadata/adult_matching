#!/usr/bin/env bash
# メーカー・シリーズのページを使い捨ての DB とアプリで確認する。使い方: bash scripts/test_catalog/e2e.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
. scripts/lib/worktree.sh
D=scripts/test_related_videos
NET=catalog-e2e-$WT_ID
cleanup() { docker rm -f -v catalog-e2e-db-$WT_ID catalog-e2e-rest-$WT_ID catalog-e2e-proxy-$WT_ID catalog-e2e-app-$WT_ID >/dev/null 2>&1 || true; docker network rm $NET >/dev/null 2>&1 || true; docker rmi catalog-e2e-app:$WT_ID catalog-e2e-browser:$WT_ID >/dev/null 2>&1 || true; }
trap cleanup EXIT; cleanup
docker network create $NET >/dev/null
docker run -d --name catalog-e2e-db-$WT_ID --network $NET --network-alias db -e POSTGRES_PASSWORD=test --tmpfs /var/lib/postgresql/data postgres:15-alpine >/dev/null
until docker exec catalog-e2e-db-$WT_ID pg_isready -h 127.0.0.1 -U postgres >/dev/null 2>&1; do sleep 1; done
p() { docker exec -i catalog-e2e-db-$WT_ID psql -q -t -A -U postgres -v ON_ERROR_STOP=1 "$@"; }
p < $D/fixtures.sql >/dev/null
p < supabase/migrations/20261225090000_add_get_related_videos.sql >/dev/null
p -c "alter table videos add column delisted_at timestamptz" >/dev/null
p < supabase/migrations/20261231100000_add_video_product_codes.sql >/dev/null
p < supabase/migrations/20261231120000_add_catalog_entities.sql >/dev/null
p < supabase/migrations/20261231150000_auto_publish_catalog.sql >/dev/null
p -c "create table if not exists fanza_rankings (source text not null default 'fanza_videoa', video_id uuid, rank int); grant select on fanza_rankings to anon" >/dev/null
p < supabase/migrations/20261231190000_add_catalog_cover.sql >/dev/null
p < supabase/migrations/20261231290000_lower_catalog_threshold.sql >/dev/null
p -c "alter table videos add column if not exists thumbnail_url text; alter table videos add column if not exists product_url text; alter table videos add column if not exists sample_video_url text; alter table performers add column if not exists fanza_actress_id text" >/dev/null
p >/dev/null <<'SQL'
update videos set maker = 'テストメーカー', series = 'テストシリーズ';
insert into catalog_entities (id, kind, key, maker_key, name, status) values
  ('aaaaaaaa-0000-4000-8000-000000000001', 'maker', catalog_key('テストメーカー'), '', 'テストメーカー', 'published'),
  ('aaaaaaaa-0000-4000-8000-000000000002', 'series', catalog_key('テストシリーズ'), catalog_key('テストメーカー'), 'テストシリーズ', 'draft');
select refresh_catalog();
update videos set thumbnail_url = 'https://pics.dmm.co.jp/test/cover.jpg';
select refresh_catalog_covers();
SQL
docker run -d --name catalog-e2e-rest-$WT_ID --network $NET --network-alias rest -e PGRST_DB_URI=postgres://postgres:test@db:5432/postgres -e PGRST_DB_SCHEMAS=public -e PGRST_DB_ANON_ROLE=anon postgrest/postgrest:v13.0.7 >/dev/null
docker run -d --name catalog-e2e-proxy-$WT_ID --network $NET --network-alias proxy -v "$PWD/$D/Caddyfile:/etc/caddy/Caddyfile:ro" caddy:2.11.4-alpine >/dev/null
docker build -q -t catalog-e2e-app:$WT_ID -f $D/app.Dockerfile . >/dev/null
docker run -d --name catalog-e2e-app-$WT_ID --network $NET --network-alias app catalog-e2e-app:$WT_ID >/dev/null
for _ in $(seq 60); do docker exec catalog-e2e-app-$WT_ID curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done
get() { docker exec catalog-e2e-app-$WT_ID curl -s -w '\nHTTP %{http_code}' "http://localhost:3000$1"; }
fail=0
expect() { # パス、期待する状態、含むはずの文字列
  body="$(get "$1")"; code="${body##*HTTP }"
  if [ "$code" = "$2" ] && { [ -z "${3:-}" ] || grep -qF "$3" <<<"$body"; }; then echo "ok   $1 $2 ${3:-}"; else echo "FAIL $1 $code (期待 $2 ${3:-})"; fail=1; fi
}
# 一覧は保存して使い回すので、DB を変えた後は保存を消してから確認する
fresh() {
  docker exec catalog-e2e-app-$WT_ID rm -rf /app/.next/cache/fetch-cache
  docker restart catalog-e2e-app-$WT_ID >/dev/null
  for _ in $(seq 60); do docker exec catalog-e2e-app-$WT_ID curl -sf -o /dev/null http://localhost:3000/privacy && break; sleep 1; done
}
M=aaaaaaaa-0000-4000-8000-000000000001
S=aaaaaaaa-0000-4000-8000-000000000002
V=00000000-0000-4000-8000-000000000001
expect /makers 200 "/makers/$M"
expect /makers 200 "cover.jpg"
expect /makers/$M 200 'テストメーカーの作品一覧'
expect "/makers/$M?page=1" 308
expect "/makers/$M?page=999" 404
expect /series 404
expect /series/$S 404
expect /makers/$S 404
expect /makers/not-a-uuid 404
expect /videos/$V 200 "href=\"/makers/$M\""
if get /videos/$V | grep -qF "/series/$S"; then echo "FAIL 未公開のシリーズへのリンクがある"; fail=1; else echo "ok   未公開にはリンクしない"; fi
p -c "update catalog_entities set status = 'published'" >/dev/null
fresh
expect /series/$S 200 'テストシリーズの作品一覧'
expect /series/$S 200 "href=\"/makers/$M\""
# 発売の期間を出す。同じメーカーのシリーズがほかになければ、その枠は出さない
expect /series/$S 200 '発売）'
if get /series/$S | grep -qF '同じメーカーのシリーズ'; then echo "FAIL ほかにないのに枠が出る"; fail=1; else echo "ok   ほかになければ枠を出さない"; fi
# 同じメーカーは作品数の多い順に 12 件まで。別のメーカーのシリーズは出さない
p >/dev/null <<SQL
insert into catalog_entities (kind, key, maker_key, name, status)
  select 'series', 'sib' || i, maker_key, '姉妹' || i, 'published' from catalog_entities, generate_series(1, 13) i where id = '$S';
insert into catalog_entities (kind, key, maker_key, name, status) values ('series', 'sibother', 'other', '他社', 'published');
insert into catalog_stats (entity_id, video_count, content_hash)
  select id, case when key = 'sibother' then 999 else substr(key, 4)::int end, 'x' from catalog_entities where key like 'sib%';
SQL
body="$(get /series/$S)"
expect /series/$S 200 '同じメーカーのシリーズ'
grep -qE '姉妹13<.*姉妹12<' <<<"$body" && echo "ok   作品数の多い順" || { echo "FAIL 作品数の多い順でない"; fail=1; }
if grep -qE '他社<|姉妹1<' <<<"$body"; then echo "FAIL 別のメーカーか 13 件目が出る"; fail=1; else echo "ok   同じメーカーの 12 件まで"; fi
# 発売前の作品があれば、そのことを書く
p -c "update catalog_stats set first_released = '2022-03-10', latest_released = now() + interval '60 days' where entity_id = '$S'" >/dev/null
expect /series/$S 200 '2022年3月〜'
expect /series/$S 200 '発売（予定を含む）'
p -c "delete from catalog_entities where key like 'sib%'" >/dev/null
# シリーズの親はメーカー: 一覧にメーカー名を出し、パンくずをメーカーにつなぐ
expect /series 200 "テストメーカー"
expect /series/$S 200 "\"position\":2,\"name\":\"テストメーカー\",\"item\":\"https://www.seihekilab.com/makers/$M\""
expect /series/$S 200 "<a href=\"/makers/$M\">テストメーカー</a><span>/</span><span>テストシリーズ</span>"
p -c "update catalog_entities set status = 'draft' where id = '$M'" >/dev/null
fresh
expect /series 200 "テストメーカー"
expect /series/$S 200 "\"position\":2,\"name\":\"シリーズ一覧\""
expect /series/$S 200 "<a href=\"/series\">シリーズ一覧</a><span>/</span><span>テストシリーズ</span>"
# メーカーのページがあるときは、一覧の見出しからつなぐ
p -c "update catalog_entities set status = 'published' where id = '$M'" >/dev/null
fresh
expect /series 200 "href=\"/makers/$M\">テストメーカー</a></h2>"
expect /series 200 "シリーズ名・メーカー名で検索"
# ジャンルの絞り込みには、画質や配信形態のタグを出さない
p -c "update catalog_stats set top_tags = '[{\"id\":\"1\",\"name\":\"テストジャンル\",\"count\":9999},{\"id\":\"2\",\"name\":\"ハイビジョン\",\"count\":9999}]'" >/dev/null
fresh
expect /series 200 ">テストジャンル</button>"
if get /series | grep -qF ">ハイビジョン</button>"; then echo "FAIL 画質のタグが絞り込みに出る"; fail=1; else echo "ok   画質のタグは出さない"; fi
# 選ぶ入り口はシリーズだけ
home="$(get /)"
if grep -qF 'href="/makers"' <<<"$home"; then echo "FAIL トップにメーカーの入り口がある"; fail=1; else echo "ok   トップにメーカーの入り口はない"; fi
grep -qF 'href="/series"' <<<"$home" && echo "ok   トップにシリーズの入り口" || { echo "FAIL トップにシリーズの入り口がない"; fail=1; }
# 代表作がまだないシリーズにもメーカー名を出す
p -c "update catalog_stats set cover_video_id = null" >/dev/null
# 保存がある間は、DB を変えても前の一覧のまま
expect /series 200 "cover.jpg"
fresh
expect /series 200 "テストメーカー"
# 絞り込みはブラウザで動くので、実際の画面で確認する。ジャンルのないシリーズを 1 つ足す
p >/dev/null <<SQL
insert into catalog_entities (id, kind, key, maker_key, name, status)
  select 'aaaaaaaa-0000-4000-8000-000000000003', 'series', 'other', maker_key, '別のシリーズ', 'published' from catalog_entities where id = '$S';
insert into catalog_stats (entity_id, video_count, content_hash) values ('aaaaaaaa-0000-4000-8000-000000000003', 1, 'x');
insert into catalog_video_order (entity_id, video_id, released_at) values ('aaaaaaaa-0000-4000-8000-000000000003', '$V', now());
-- 作品数が 1 本でもランキングにある「別のシリーズ」が、作品数だけ多いシリーズより先に並ぶ
delete from catalog_video_order where entity_id = '$S' and video_id = '$V';
insert into fanza_rankings (video_id, rank) values ('$V', 1);
insert into catalog_entities (kind, key, maker_key, name, status)
  select 'series', n, maker_key, n, 'published' from catalog_entities, unnest(array['大型シリーズ', '追加シリーズ1', '追加シリーズ2', '追加シリーズ3']) n where id = '$S';
insert into catalog_stats (entity_id, video_count, content_hash)
  select id, case when name = '大型シリーズ' then 9999 else 2 end, 'x' from catalog_entities where name = '大型シリーズ' or name like '追加シリーズ%';
-- 作品数は多いがランキングにないメーカーは、後ろに並ぶ
insert into catalog_entities (kind, key, maker_key, name, status) values
  ('maker', 'big', '', '別会社', 'published'), ('series', 'bigs', 'big', '別会社のシリーズ', 'published');
insert into catalog_stats (entity_id, video_count, content_hash) select id, 100000, 'x' from catalog_entities where key in ('big', 'bigs');
SQL
fresh
docker build -q -t catalog-e2e-browser:$WT_ID -f $D/e2e.Dockerfile . >/dev/null
docker run --rm --network $NET -v "$PWD/scripts/test_catalog/e2e.mjs:/test/catalog.mjs:ro" catalog-e2e-browser:$WT_ID node catalog.mjs || fail=1
# 1 ページに収まらない件数にする。人気も作品数も低いメーカーなので、2 ページ目に並ぶ
p >/dev/null <<SQL
insert into catalog_entities (kind, key, maker_key, name, status)
  select 'series', 'bulk' || i, 'bulk' || (i % 30), '量産シリーズ' || i, 'published' from generate_series(1, 450) i;
insert into catalog_stats (entity_id, video_count, content_hash) select id, 1, 'x' from catalog_entities where key like 'bulk%';
SQL
fresh
expect /series 200 'href="/series?page=2"'
expect "/series?page=2" 200 '<link rel="canonical" href="https://www.seihekilab.com/series?page=2"'
expect "/series?page=2" 200 '量産シリーズ'
expect "/series?page=1" 308
expect "/series?page=99" 404
expect "/series?page=abc" 404
docker run --rm --network $NET -e PAGED=1 -v "$PWD/scripts/test_catalog/e2e.mjs:/test/catalog.mjs:ro" catalog-e2e-browser:$WT_ID node catalog.mjs || fail=1
exit $fail
