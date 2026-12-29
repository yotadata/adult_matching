-- 作品を取り込んだときに、配信品番と販売店の品番を video_identifiers に足す。
-- 取り込みの経路（FANZA、MGS、バックフィル）ごとに書かず、videos への書き込みで一か所にする。

create function public.add_video_identifiers() returns trigger
language plpgsql set search_path = '' as $$
begin
  insert into public.video_identifiers (video_id, id_type, value, source)
  select new.id, x.id_type, x.value, x.source
  from (values
    ('delivery', case when new.source = 'mgs' then regexp_replace(new.external_id, '^mgs_', '') else new.external_id end,
                 case when new.source = 'mgs' then 'mgs' else 'fanza_api' end),
    ('retailer', case when new.source = 'mgs' then new.maker_code end, 'mgs')
  ) x(id_type, value, source)
  where new.source in ('FANZA', 'FANZA_AMATEUR', 'mgs') and x.value ~ '[0-9A-Za-z]'
  on conflict do nothing;
  return null;
end
$$;

create trigger videos_add_identifiers after insert on public.videos
  for each row execute function public.add_video_identifiers();
create trigger videos_update_identifiers after update of external_id, maker_code, source on public.videos
  for each row when (old.external_id is distinct from new.external_id
    or old.maker_code is distinct from new.maker_code or old.source is distinct from new.source)
  execute function public.add_video_identifiers();

-- 投入の後に取り込まれた分を埋める
insert into public.video_identifiers (video_id, id_type, value, source)
select v.id, x.id_type, x.value, x.source
from public.videos v
cross join lateral (values
  ('delivery', case when v.source = 'mgs' then regexp_replace(v.external_id, '^mgs_', '') else v.external_id end,
               case when v.source = 'mgs' then 'mgs' else 'fanza_api' end),
  ('retailer', case when v.source = 'mgs' then v.maker_code end, 'mgs')
) x(id_type, value, source)
where v.id in (select v2.id from public.videos v2
               except select i.video_id from public.video_identifiers i where i.id_type = 'delivery')
  and v.source in ('FANZA', 'FANZA_AMATEUR', 'mgs') and x.value ~ '[0-9A-Za-z]'
on conflict do nothing;
