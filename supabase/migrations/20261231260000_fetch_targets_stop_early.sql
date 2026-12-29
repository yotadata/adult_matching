-- 対象の取り出しが本番で 39 秒かかり、REST の打ち切り（8 秒）を超えていた。
-- 結合を使うと全作品を調べてから並べ替えるため、行ごとの参照にして、件数がそろった所で止まる形にする。
-- 本番の読み取りで 1,000 件が 0.13 秒。対象の選び方は変えない。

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
    -- offset 0 は、ふつうの結合にまとめられて順番が失われるのを防ぐ
    left join lateral (
      select k.video_id, k.status, k.attempts, k.checked_at
      from public.video_identifier_checks k where k.video_id = v.id offset 0
    ) c on true
    where v.source in ('FANZA', 'FANZA_AMATEUR') and v.delisted_at is null
      and (c.video_id is null
        or ((c.status in ('not_rendered', 'other_work', 'error')
             or (c.status in ('no_field', 'not_found') and v.product_released_at > now() - interval '30 days'))
            and c.attempts < 3 and c.checked_at < now() - interval '7 days'))
      and (select true from public.video_tags vt join public.tags t on t.id = vt.tag_id
           where vt.video_id = v.id and t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')
           limit 1) is null
    order by v.product_released_at desc nulls last, v.id
    limit %s
  $q$, room);
end
$$;

-- 過去分が進むと読み飛ばす作品が増えて遅くなる。PostgREST は関数の statement_timeout を呼び出しに適用する
alter function public.fanza_code_fetch_targets(int) set statement_timeout = '120s';
alter function public.add_delivery_identifiers() set statement_timeout = '120s';
