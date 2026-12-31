-- 検索用の表が作品の変更に追従し、キーワードと他の条件を組み合わせても絞れることの確認。
-- assert.sql の後に流す
create function pg_temp.hits(q text, performer uuid default null, maker_name text default null) returns text language sql as $$
  select coalesce(string_agg(right(e->>'external_id', 1), ',' order by ord), '')
  from json_array_elements(public.explore_videos(p_query => q, p_performer_id => performer, p_maker => maker_name))
    with ordinality as t(e, ord)
$$;
create function pg_temp.expect(label text, got text, expected text) returns void language plpgsql as $$
begin
  if got is distinct from expected then raise exception 'NG %: expected [%] got [%]', label, expected, got; end if;
end $$;
begin;
select pg_temp.expect('performer filter', pg_temp.hits('旅行', '00000000-0000-4000-8000-0000000000a1'), '1');
update videos set maker = 'Sample Maker' where external_id in ('es-2', 'es-4');
select pg_temp.expect('maker updated, any case', pg_temp.hits('sample'), '4,2');
select pg_temp.expect('maker filter', pg_temp.hits('冬', null, 'Sample Maker'), '2');
update videos set title = '春の散歩' where external_id = 'es-1';
select pg_temp.expect('title updated', pg_temp.hits('春'), '1');
update videos set delisted_at = now() where external_id = 'es-1';
select pg_temp.expect('delisted', pg_temp.hits('春'), '');
update videos set delisted_at = null where external_id = 'es-1';
select pg_temp.expect('relisted', pg_temp.hits('春'), '1');
delete from videos where external_id = 'es-1';
select pg_temp.expect('deleted', pg_temp.hits('春'), '');
insert into videos (id, external_id, source, title, product_released_at)
values ('00000000-0000-4000-8000-0000000000b7', 'es-7', 'FANZA', '春の新作', '2026-02-01');
select pg_temp.expect('inserted', pg_temp.hits('春'), '7');
-- % と _ は列の境目をまたがない
update videos set title = 'XxTitle', maker = 'YyMaker', series = 'ZzSeries' where external_id = 'es-7';
select pg_temp.expect('wildcard across columns ' || q, pg_temp.hits(q), '')
from unnest(array['XxTitle_YyMaker', 'title%maker', 'Maker_Zz', 'e%z']) q;
select pg_temp.expect('wildcard in a column', pg_temp.hits('xx%tle yy_aker'), '7');
update videos set title = '春の新作', maker = null, series = null where external_id = 'es-7';
-- 順位のある作品が先
insert into fanza_rankings (video_id, rank, source, external_id)
values ('00000000-0000-4000-8000-0000000000b2', 1, 'test', 'es-2');
select pg_temp.expect('ranked first', pg_temp.hits('の'), '2,7,6,4');
select pg_temp.expect('paging', (select coalesce(string_agg(right(e->>'external_id', 1), ','), '')
  from json_array_elements(public.explore_videos(p_query => 'の', p_limit => 2, p_offset => 2)) e), '6,4');
-- ログイン中の除外タグ
insert into tags (id, name) values ('00000000-0000-4000-8000-0000000000c1', '除外');
insert into video_tags (video_id, tag_id) values ('00000000-0000-4000-8000-0000000000b2', '00000000-0000-4000-8000-0000000000c1');
insert into auth.users (id) values ('00000000-0000-4000-8000-0000000000d1');
insert into user_excluded_tags (user_id, tag_id) values ('00000000-0000-4000-8000-0000000000d1', '00000000-0000-4000-8000-0000000000c1');
select set_config('request.jwt.claim.sub', '00000000-0000-4000-8000-0000000000d1', true),
  set_config('request.jwt.claims', '{"sub":"00000000-0000-4000-8000-0000000000d1"}', true);
select pg_temp.expect('excluded tag', pg_temp.hits('の'), '7,6,4');
rollback;
set role anon;
do $$
begin
  perform 1 from public.video_search_texts;
  raise exception 'NG anon can read video_search_texts';
exception when insufficient_privilege then null;
end $$;
