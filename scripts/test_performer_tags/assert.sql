\set p '20000000-0000-4000-8000-000000000001'
create function check_that(label text, ok boolean) returns void language plpgsql as $$
begin if ok is not true then raise exception 'FAIL %', label; end if; end $$;

set role anon;
select check_that('VR と画質のタグは出さない',
  (select array_agg(name order by name collate "C") from get_performer_genres(:'p'))
  = (select array_agg(n order by n collate "C") from unnest(array['多いタグ', '少ないタグ', 'ほぼ全部', '四本', '五本', '一本']) n));
select check_that('1 本でもページは作る', (select (r->>'total')::int = 1 and jsonb_array_length(r->'video_ids') = 1 and not (r->>'indexable')::boolean
  from get_performer_tag_page(:'p', '10000000-0000-4000-8000-000000000015', 0, 24) r));
select check_that('境界: 5 本は出し 4 本は出さない。ちょうど 8 割は出さない',
  performer_tag_indexable(5, 100) and not performer_tag_indexable(4, 100)
  and performer_tag_indexable(79, 100) and not performer_tag_indexable(8, 10));
-- 対象 29 本。多いタグは 29 本（10 割）、ほぼ全部は 25 本（86%）、五本は 5 本、四本は 4 本
select check_that('検索に出すのは 5 本以上かつ 8 割未満',
  (select array_agg(name) from get_performer_genres(:'p') where indexable) = array['五本']);
select check_that('VR の作品は数えない', (get_performer_tag_page(:'p', '10000000-0000-4000-8000-000000000014', 0, 24)->>'total')::int = 5);
select check_that('対象外のタグは 0 本',
  (get_performer_tag_page(:'p', '10000000-0000-4000-8000-000000000011', 0, 24)->>'total')::int = 0
  and (get_performer_tag_page(:'p', '10000000-0000-4000-8000-000000000010', 0, 24)->>'total')::int = 0);
select check_that('新しい順に 1 ページ分', (select r->'video_ids'->>0 = vid(29)::text and jsonb_array_length(r->'video_ids') = 24
  from get_performer_tag_page(:'p', '10000000-0000-4000-8000-000000000001', 0, 24) r));
select check_that('共演者とシリーズ', (select r->'costars'->0->>'name' = '共演者' and r->'series'->0->>'name' = 'テストシリーズ'
  from get_performer_tag_page(:'p', '10000000-0000-4000-8000-000000000014', 0, 24) r));
reset role;

select refresh_performer_tag_index();
select check_that('索引の表は条件を満たす組み合わせだけ',
  (select array_agg(t.name || ':' || i.video_count order by i.video_count) from performer_tag_index i join tags t on t.id = i.tag_id)
  = array['五本:5', '五本:6']);
create temp table before as select id, content_updated_at from performer_tag_index;
select pg_sleep(0.05);
select refresh_performer_tag_index();
select check_that('変化がなければ更新日は動かない',
  not exists (select 1 from performer_tag_index i join before b using (id) where i.content_updated_at <> b.content_updated_at));
delete from video_tags where video_id = vid(46) and tag_id = '10000000-0000-4000-8000-000000000014';
delete from video_tags where video_id = vid(1) and tag_id = '10000000-0000-4000-8000-000000000014';
select refresh_performer_tag_index();
select check_that('条件を外れた組み合わせは消え、減ったものは更新する', (select count(*) = 1 and min(video_count) = 5 from performer_tag_index));
insert into video_tags values (vid(46), '10000000-0000-4000-8000-000000000014'), (vid(1), '10000000-0000-4000-8000-000000000014');
select refresh_performer_tag_index();
set role anon;
select check_that('anon は作り直せない', not has_function_privilege('refresh_performer_tag_index()', 'execute'));
reset role;
