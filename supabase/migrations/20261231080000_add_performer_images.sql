-- 女優の顔写真（FANZA 女優検索 API の URL）と、女優・ジャンル一覧の上部に出すデータ
alter table public.performers add column if not exists image_url text;

-- 読みの取り込みと同じ呼び出しで顔写真も入れる。image がない場合は保存済みの値を残す
-- items は [{"id": FANZA の女優 ID, "ruby": 読み, "name": FANZA の表記, "image": 顔写真の URL}]
create or replace function public.set_performer_rubies(items jsonb) returns integer
language sql security definer set search_path = public as $$
  with incoming as (
    select i.id, coalesce(i.ruby, '') as ruby, i.name,
      case when i.image like 'https://%' then i.image end as image,
      -- 括弧内の名義（2 番目以降）
      (regexp_split_to_array(regexp_replace(normalize(coalesce(i.name, ''), NFKC), '\s', '', 'g'), '[()、,]+'))[2:] as aliases
    from jsonb_to_recordset(items) as i(id text, ruby text, name text, image text)
  ), target as (
    select p.id as performer_id,
      case when i.ruby <> '' then i.ruby else p.ruby end as ruby,
      case when regexp_replace(normalize(p.name, NFKC), '\s', '', 'g') = any(i.aliases) then i.name else p.name end as name,
      coalesce(i.image, p.image_url) as image_url
    from performers p join incoming i on p.fanza_actress_id = i.id
  ), updated as (
    update performers p set ruby = t.ruby, name = t.name, image_url = t.image_url
    from target t
    where p.id = t.performer_id
      and (p.ruby is distinct from t.ruby or p.name is distinct from t.name or p.image_url is distinct from t.image_url)
    returning 1
  )
  select count(*)::int from updated
$$;

-- 「人気の女優」。ランキング作品の出演者を順位順に返す。総集編などで大勢が並ばないよう、出演者 2 人までの作品を使う
create or replace function public.get_popular_performers(p_limit integer default 16)
returns jsonb
language sql stable security definer set search_path = public, pg_temp
as $$
  with ranked as (
    select r.video_id, min(r.rank) as best_rank
    from fanza_rankings r join videos v on v.id = r.video_id
    where v.delisted_at is null
    group by r.video_id
  ), solo as (
    select k.video_id, k.best_rank from ranked k
    where (select count(*) from video_performers vp where vp.video_id = k.video_id) <= 2
  )
  select coalesce(jsonb_agg(to_jsonb(t) - 'best_rank' order by t.best_rank, t.id), '[]'::jsonb)
  from (
    select p.id, p.name, p.image_url, min(s.best_rank) as best_rank
    from solo s
    join video_performers vp on vp.video_id = s.video_id
    join listed_performers l on l.id = vp.performer_id
    join performers p on p.id = l.id
    where p.image_url is not null
    group by p.id, p.name, p.image_url
    order by min(s.best_rank), p.id
    limit least(greatest(p_limit, 1), 48)
  ) t
$$;

-- 「人気ジャンル」の画像の候補。ジャンルごとにランキング上位の作品を 6 件まで返し、画面側で重複を避けて選ぶ
create or replace function public.get_tag_covers(p_tag_ids uuid[])
returns jsonb
language sql stable security definer set search_path = public, pg_temp
as $$
  with ranked as (
    select r.video_id, min(r.rank) as best_rank
    from fanza_rankings r join videos v on v.id = r.video_id
    where v.delisted_at is null and v.thumbnail_url is not null and v.sample_video_url is not null
      and v.source <> 'FANZA_ANIME'
    group by r.video_id
  )
  select coalesce(jsonb_object_agg(t.tag_id, c.covers), '{}'::jsonb)
  from unnest(p_tag_ids[1:24]) as t(tag_id)
  cross join lateral (
    select jsonb_agg(to_jsonb(x) - 'best_rank' order by x.best_rank, x.id) as covers
    from (
      select v.id, v.source, v.thumbnail_url, v.image_urls, k.best_rank
      from ranked k
      join video_tags vt on vt.video_id = k.video_id and vt.tag_id = t.tag_id
      join videos v on v.id = k.video_id
      order by k.best_rank, v.id
      limit 6
    ) x
  ) c
  where c.covers is not null
$$;

revoke execute on function public.get_popular_performers(integer), public.get_tag_covers(uuid[]) from public;
grant execute on function public.get_popular_performers(integer), public.get_tag_covers(uuid[]) to anon, authenticated, service_role;
