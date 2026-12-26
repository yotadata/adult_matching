-- 同じ人の登録が 2 件あるものを 1 件にまとめる（docs/features/performer_list.md）。
-- 古い行は消さず FANZA の女優 ID も残す。ID を外すと取り込みが同じ人を作り直すため。
alter table public.performers add column if not exists merged_into uuid references public.performers(id);

-- 統合済みの行に紐づいた出演は、挿入の後で統合先に移す。
-- 取り込みは古い ID と統合先の ID を 1 回の upsert で送ることがあり、挿入前に付け替えると重複エラーになる
create or replace function public.redirect_merged_performer() returns trigger
language plpgsql security definer set search_path = public as $$
begin
  if exists (select 1 from inserted i join performers p on p.id = i.performer_id where p.merged_into is not null) then
    insert into video_performers (video_id, performer_id)
      select i.video_id, p.merged_into from inserted i join performers p on p.id = i.performer_id
      where p.merged_into is not null
      on conflict do nothing;
    delete from video_performers v using inserted i, performers p
      where v.video_id = i.video_id and v.performer_id = i.performer_id
        and p.id = i.performer_id and p.merged_into is not null;
  end if;
  return null;
end $$;

drop trigger if exists redirect_merged_performer on public.video_performers;
create trigger redirect_merged_performer after insert on public.video_performers
  referencing new table as inserted
  for each statement execute function public.redirect_merged_performer();

-- 戻せるように、付け替える前の紐づけを残す
create table if not exists public.performer_merged_videos (
  video_id uuid not null,
  performer_id uuid not null,
  primary key (video_id, performer_id)
);
alter table public.performer_merged_videos enable row level security;

create or replace function public.merge_performer(from_id uuid, to_id uuid) returns void
language plpgsql security definer set search_path = public as $$
begin
  if from_id = to_id
    or not exists (select 1 from performers where id = from_id)
    or not exists (select 1 from performers where id = to_id and merged_into is null) then
    raise exception '統合できない組です: % -> %', from_id, to_id;
  end if;
  update performers set merged_into = to_id where id = from_id;
  insert into performer_merged_videos (video_id, performer_id)
    select video_id, performer_id from video_performers where performer_id = from_id
    on conflict do nothing;
  insert into video_performers (video_id, performer_id)
    select video_id, to_id from video_performers where performer_id = from_id
    on conflict do nothing;
  delete from video_performers where performer_id = from_id;
end $$;
revoke execute on function public.merge_performer(uuid, uuid) from public, anon, authenticated;
grant execute on function public.merge_performer(uuid, uuid) to service_role;

-- 同じ品番の FANZA 版の出演者で同じ人と確認した 3 組
select public.merge_performer(m.from_id, m.to_id)
from (values
  ('04c6f0bd-6672-4bfb-a325-5d055ab8b0b0'::uuid, '715dc5d9-c8ac-4309-b688-c1ca277e5bd2'::uuid), -- 西園寺美緒
  ('286b05e8-0687-40d1-9a51-7638bc2f5ae8'::uuid, '6c9db92e-e0af-4d41-81f7-c7f7f6a28594'::uuid), -- 真野祈
  ('7c2eb2da-0207-492b-ac83-d4ca736055d1'::uuid, '84bce7af-a92f-4058-9cee-da853aa5c0d8'::uuid)  -- 川上ゆう
) as m(from_id, to_id)
where exists (select 1 from public.performers p where p.id = m.from_id);

refresh materialized view public.listed_performers;
