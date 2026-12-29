-- REST API からの問い合わせは 8 秒で打ち切られる。本番で超えた 2 つの関数を速くする。

create index videos_fanza_code_targets_idx on public.videos (product_released_at desc nulls last, id)
  where source in ('FANZA', 'FANZA_AMATEUR') and delisted_at is null;
create index videos_created_at_idx on public.videos (created_at);

-- 直近 14 日に取り込んだ作品だけを見る。それより前の抜けは scripts/load_video_identifiers で埋める
create or replace function public.add_delivery_identifiers() returns integer
language plpgsql set search_path = '' as $$
declare
  missing uuid[];
  added integer;
begin
  -- 足りない作品を先に確定させる。挿入しながら探すと、表が空のときに終わらない
  missing := array(
    select v.id from public.videos v
    where v.created_at >= now() - interval '14 days'
      and not exists (select 1 from public.video_identifiers i where i.video_id = v.id and i.id_type = 'delivery'));

  insert into public.video_identifiers (video_id, id_type, value, source)
  select v.id, x.id_type, x.value, x.source
  from public.videos v
  cross join lateral (values
    ('delivery', case when v.source = 'mgs' then regexp_replace(v.external_id, '^mgs_', '') else v.external_id end,
                 case when v.source = 'mgs' then 'mgs' else 'fanza_api' end),
    ('retailer', case when v.source = 'mgs' then v.maker_code end, 'mgs')
  ) x(id_type, value, source)
  where v.id = any (missing) and v.source in ('FANZA', 'FANZA_AMATEUR', 'mgs') and x.value ~ '[0-9A-Za-z]'
  on conflict do nothing;
  get diagnostics added = row_count;
  return added;
end
$$;

-- 対象の選び方は変えない。件数を埋め込んで実行し、発売日の索引を先頭からたどる計画にする
create or replace function public.fanza_code_fetch_targets(p_limit int)
returns table (video_id uuid, external_id text, source text, attempts int)
language plpgsql stable set search_path = '' as $$
declare
  room int := greatest(0, least(p_limit, 1000 - (
    select count(*) from public.video_identifier_checks k
    where k.checked_at >= date_trunc('day', now() at time zone 'Asia/Tokyo') at time zone 'Asia/Tokyo')));
begin
  return query execute format($q$
    select v.id, v.external_id, v.source, coalesce(c.attempts, 0)
    from public.videos v
    left join public.video_identifier_checks c on c.video_id = v.id
    where v.source in ('FANZA', 'FANZA_AMATEUR') and v.delisted_at is null
      and (c.video_id is null
        or ((c.status in ('not_rendered', 'other_work', 'error')
             or (c.status in ('no_field', 'not_found') and v.product_released_at > now() - interval '30 days'))
            and c.attempts < 3 and c.checked_at < now() - interval '7 days'))
      and not exists (
        select 1 from public.video_tags vt join public.tags t on t.id = vt.tag_id
        where vt.video_id = v.id and t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR'))
    order by v.product_released_at desc nulls last, v.id
    limit %s
  $q$, room);
end
$$;
