-- 移行した行と、トリガーによる同期を確認する。最後に rollback して画面テスト用のデータは変えない
begin;
create function pg_temp.check_sync(label text) returns void language plpgsql as $$
begin
  if exists (
    (select vt.video_id, vt.tag_id, coalesce(v.product_released_at, '-infinity') from video_tags vt join videos v on v.id = vt.video_id
     except select video_id, tag_id, released_at from tag_video_order)
    union all
    (select video_id, tag_id, released_at from tag_video_order
     except select vt.video_id, vt.tag_id, coalesce(v.product_released_at, '-infinity') from video_tags vt join videos v on v.id = vt.video_id)
  ) then raise exception '%: tag_video_order がずれている', label; end if;
  if exists (
    select 1 from tags t
    left join tag_video_totals c on c.tag_id = t.id
    where coalesce(c.video_count, 0) <> (select count(*) from video_tags where tag_id = t.id)
  ) then raise exception '%: tag_video_totals がずれている', label; end if;
  if exists (
    (select vp.video_id, vp.performer_id, coalesce(v.product_released_at, '-infinity') from video_performers vp join videos v on v.id = vp.video_id
     except select video_id, performer_id, released_at from performer_video_order)
    union all
    (select video_id, performer_id, released_at from performer_video_order
     except select vp.video_id, vp.performer_id, coalesce(v.product_released_at, '-infinity') from video_performers vp join videos v on v.id = vp.video_id)
  ) then raise exception '%: performer_video_order がずれている', label; end if;
end $$;

select pg_temp.check_sync('移行直後');
-- 取り込みと同じ upsert（重複あり）
insert into video_tags values (vid(1), '10000000-0000-4000-8000-000000000001'), (vid(70), '10000000-0000-4000-8000-000000000001')
  on conflict (video_id, tag_id) do update set tag_id = excluded.tag_id;
insert into video_performers values (vid(1), '20000000-0000-4000-8000-000000000001'), (vid(70), '20000000-0000-4000-8000-000000000001')
  on conflict do nothing;
select pg_temp.check_sync('upsert');
update video_tags set tag_id = '10000000-0000-4000-8000-000000000003' where video_id = vid(2) and tag_id = '10000000-0000-4000-8000-000000000002';
select pg_temp.check_sync('タグの付け替え');
update videos set product_released_at = null where id = vid(3);
update videos set product_released_at = '2030-01-01' where id = vid(4);
select pg_temp.check_sync('発売日の訂正');
delete from video_tags where video_id = vid(5);
delete from videos where id = vid(6);
select pg_temp.check_sync('削除');
delete from tags where id = '10000000-0000-4000-8000-000000000001';
select pg_temp.check_sync('タグ削除');

set local role anon;
do $$ begin
  insert into tag_video_order values (vid(1), vid(1), now());
  raise exception 'anon が書き込めてしまう';
exception when insufficient_privilege then null; end $$;
rollback;
