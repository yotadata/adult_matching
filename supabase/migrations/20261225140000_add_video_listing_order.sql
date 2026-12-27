-- 出演者詳細・タグ詳細の「発売日の新しい順」ページ送り用の並び順テーブル。
-- 実行時に video_tags と videos を結合して並べ替えると、本番の未キャッシュ条件で
-- 約 2,000 件のタグでも anon の 3 秒を超えた（videos 本体へのランダム読み込みが支配的）。
-- 「タグ（出演者）→ 発売日順の作品 ID」を索引で持ち、読む量を OFFSET + 件数に抑える。
-- 仕様: docs/features/video_listing_pages.md

-- 既存行の取り込みがあるため、この適用中だけ制限を外す
set statement_timeout = 0;
set work_mem = '64MB';

create table public.tag_video_order (
  video_id uuid not null,
  tag_id uuid not null,
  released_at timestamptz not null,
  primary key (video_id, tag_id)
);

create table public.performer_video_order (
  video_id uuid not null,
  performer_id uuid not null,
  released_at timestamptz not null,
  primary key (video_id, performer_id)
);

-- タグは最大約 15.5 万件あり、毎回数えると未キャッシュで 3 秒を超えるため保持する
create table public.tag_video_totals (
  tag_id uuid primary key references public.tags (id) on delete cascade,
  video_count bigint not null
);

-- タグ側の同期（video_tags の追加・削除・付け替え）
create function public.sync_tag_video_order() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  if tg_op = 'TRUNCATE' then
    truncate public.tag_video_order, public.tag_video_totals;
    return null;
  end if;

  if tg_op in ('DELETE', 'UPDATE') then
    with gone as (
      delete from public.tag_video_order o using old_rows r
      where o.video_id = r.video_id and o.tag_id = r.tag_id
      returning o.tag_id
    )
    update public.tag_video_totals t set video_count = t.video_count - g.n
    from (select tag_id, count(*) as n from gone group by tag_id) g
    where t.tag_id = g.tag_id;
  end if;

  if tg_op in ('INSERT', 'UPDATE') then
    with added as (
      insert into public.tag_video_order (video_id, tag_id, released_at)
      select r.video_id, r.tag_id, coalesce(v.product_released_at, '-infinity')
      from new_rows r join public.videos v on v.id = r.video_id
      on conflict do nothing
      returning tag_id
    )
    insert into public.tag_video_totals as t (tag_id, video_count)
    select tag_id, count(*) from added group by tag_id order by tag_id
    on conflict (tag_id) do update set video_count = t.video_count + excluded.video_count;
  end if;
  return null;
end $$;

create function public.sync_performer_video_order() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  if tg_op = 'TRUNCATE' then
    truncate public.performer_video_order;
    return null;
  end if;

  if tg_op in ('DELETE', 'UPDATE') then
    delete from public.performer_video_order o using old_rows r
    where o.video_id = r.video_id and o.performer_id = r.performer_id;
  end if;

  if tg_op in ('INSERT', 'UPDATE') then
    insert into public.performer_video_order (video_id, performer_id, released_at)
    select r.video_id, r.performer_id, coalesce(v.product_released_at, '-infinity')
    from new_rows r join public.videos v on v.id = r.video_id
    on conflict do nothing;
  end if;
  return null;
end $$;

-- 発売日の訂正を反映する。値が変わらない upsert では何も書かない
create function public.sync_video_order_released_at() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  update public.tag_video_order set released_at = coalesce(new.product_released_at, '-infinity')
  where video_id = new.id;
  update public.performer_video_order set released_at = coalesce(new.product_released_at, '-infinity')
  where video_id = new.id;
  return null;
end $$;

-- 取り込みと競合しないよう、トリガーを先に作ってから既存行を移す
create trigger video_tags_order_insert after insert on public.video_tags
  referencing new table as new_rows for each statement execute function public.sync_tag_video_order();
create trigger video_tags_order_delete after delete on public.video_tags
  referencing old table as old_rows for each statement execute function public.sync_tag_video_order();
create trigger video_tags_order_update after update on public.video_tags
  referencing old table as old_rows new table as new_rows for each statement execute function public.sync_tag_video_order();
create trigger video_tags_order_truncate after truncate on public.video_tags
  for each statement execute function public.sync_tag_video_order();

create trigger video_performers_order_insert after insert on public.video_performers
  referencing new table as new_rows for each statement execute function public.sync_performer_video_order();
create trigger video_performers_order_delete after delete on public.video_performers
  referencing old table as old_rows for each statement execute function public.sync_performer_video_order();
create trigger video_performers_order_update after update on public.video_performers
  referencing old table as old_rows new table as new_rows for each statement execute function public.sync_performer_video_order();
create trigger video_performers_order_truncate after truncate on public.video_performers
  for each statement execute function public.sync_performer_video_order();

create trigger videos_order_released_at after update of product_released_at on public.videos
  for each row when (old.product_released_at is distinct from new.product_released_at)
  execute function public.sync_video_order_released_at();

-- 読む順に並べて格納し、1 ページ分が近いブロックに収まるようにする
insert into public.tag_video_order (video_id, tag_id, released_at)
select vt.video_id, vt.tag_id, coalesce(v.product_released_at, '-infinity')
from public.video_tags vt join public.videos v on v.id = vt.video_id
order by vt.tag_id, 3, vt.video_id
on conflict do nothing;

insert into public.performer_video_order (video_id, performer_id, released_at)
select vp.video_id, vp.performer_id, coalesce(v.product_released_at, '-infinity')
from public.video_performers vp join public.videos v on v.id = vp.video_id
order by vp.performer_id, 3, vp.video_id
on conflict do nothing;

insert into public.tag_video_totals (tag_id, video_count)
select tag_id, count(*) from public.tag_video_order group by tag_id
on conflict (tag_id) do update set video_count = excluded.video_count;

create index tag_video_order_listing_idx on public.tag_video_order (tag_id, released_at, video_id);
create index performer_video_order_listing_idx on public.performer_video_order (performer_id, released_at, video_id);

-- 読み取り専用で公開する。書き込みはトリガー（所有者権限）だけ
alter table public.tag_video_order enable row level security;
alter table public.performer_video_order enable row level security;
alter table public.tag_video_totals enable row level security;
create policy "read tag_video_order" on public.tag_video_order for select to anon, authenticated using (true);
create policy "read performer_video_order" on public.performer_video_order for select to anon, authenticated using (true);
create policy "read tag_video_totals" on public.tag_video_totals for select to anon, authenticated using (true);
revoke all on public.tag_video_order, public.performer_video_order, public.tag_video_totals from anon, authenticated;
grant select on public.tag_video_order, public.performer_video_order, public.tag_video_totals to anon, authenticated, service_role;

analyze public.tag_video_order;
analyze public.performer_video_order;
analyze public.tag_video_totals;

reset work_mem;
reset statement_timeout;
