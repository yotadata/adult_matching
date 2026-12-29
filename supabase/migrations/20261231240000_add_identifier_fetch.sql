-- FANZA の作品ページからメーカー品番を毎日取るための、確認の記録と対象の選び方。
-- 値は video_identifiers に入れる。ここには、どの作品をいつ見て、どうだったかだけを持つ。

create table public.video_identifier_checks (
  video_id   uuid primary key references public.videos (id) on delete cascade,
  status     text not null check (status in ('ok', 'no_field', 'not_rendered', 'other_work', 'not_found', 'error')),
  attempts   int not null default 1,
  checked_at timestamptz not null default now()
);
alter table public.video_identifier_checks enable row level security;
revoke all on public.video_identifier_checks from anon, authenticated;
grant select, insert, update, delete on public.video_identifier_checks to service_role;

-- 取り込んだ作品の配信品番と販売店の品番を、まだない分だけ足す。条件は scripts/load_video_identifiers と同じ
create function public.add_delivery_identifiers() returns integer
language sql set search_path = '' as $$
  with added as (
    insert into public.video_identifiers (video_id, id_type, value, source)
    select v.id, x.id_type, x.value, x.source
    from public.videos v
    cross join lateral (values
      ('delivery', case when v.source = 'mgs' then regexp_replace(v.external_id, '^mgs_', '') else v.external_id end,
                   case when v.source = 'mgs' then 'mgs' else 'fanza_api' end),
      ('retailer', case when v.source = 'mgs' then v.maker_code end, 'mgs')
    ) x(id_type, value, source)
    where v.source in ('FANZA', 'FANZA_AMATEUR', 'mgs') and x.value ~ '[0-9A-Za-z]'
      -- 行ごとの not exists は、表が空だと挿入した行を毎回読み直して終わらないので、先に差をまとめて取る
      and v.id in (select v2.id from public.videos v2
                   except select i.video_id from public.video_identifiers i where i.id_type = 'delivery')
    on conflict do nothing
    returning 1
  )
  select count(*)::int from added
$$;

-- 作品ページを見る対象。発売日の新しい順なので、新作が先になり、残りの枠で過去分が埋まる。
-- 配信終了と VR（サイトに出さない）は見ない。読めなかった作品は、7 日あけて 3 回まで。
-- 発売から 30 日以内（予約を含む）の作品は、欄やページがなくても後で出るかもしれないので同じ条件で見直す。
-- 日本時間の 1 日に 1,000 件まで（実行を何度しても超えない。運営者の承認の範囲）
create function public.fanza_code_fetch_targets(p_limit int)
returns table (video_id uuid, external_id text, source text, attempts int)
language sql stable set search_path = '' as $$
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
  limit greatest(0, least(p_limit, 1000 - (
    select count(*) from public.video_identifier_checks k
    where k.checked_at >= date_trunc('day', now() at time zone 'Asia/Tokyo') at time zone 'Asia/Tokyo')))
$$;

revoke execute on function public.add_delivery_identifiers() from public, anon, authenticated;
revoke execute on function public.fanza_code_fetch_targets(int) from public, anon, authenticated;
grant execute on function public.add_delivery_identifiers() to service_role;
grant execute on function public.fanza_code_fetch_targets(int) to service_role;
