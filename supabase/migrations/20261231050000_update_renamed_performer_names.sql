-- 改名した女優は FANZA が「新名義（旧名義）」で返す。読みは両方を連ねたものなので、
-- 保存済みの名前が括弧内の名義だけだと表示と並び順がずれる。その場合は FANZA の表記に更新する。
-- items は [{"id": FANZA の女優 ID, "ruby": 読み, "name": FANZA の表記}]
create or replace function public.set_performer_rubies(items jsonb) returns integer
language sql security definer set search_path = public as $$
  with incoming as (
    select i.id, coalesce(i.ruby, '') as ruby, i.name,
      -- 括弧内の名義（2 番目以降）
      (regexp_split_to_array(regexp_replace(normalize(coalesce(i.name, ''), NFKC), '\s', '', 'g'), '[()、,]+'))[2:] as aliases
    from jsonb_to_recordset(items) as i(id text, ruby text, name text)
  ), target as (
    select p.id as performer_id,
      case when i.ruby <> '' then i.ruby else p.ruby end as ruby,
      case when regexp_replace(normalize(p.name, NFKC), '\s', '', 'g') = any(i.aliases) then i.name else p.name end as name
    from performers p join incoming i on p.fanza_actress_id = i.id
  ), updated as (
    update performers p set ruby = t.ruby, name = t.name
    from target t
    where p.id = t.performer_id and (p.ruby is distinct from t.ruby or p.name is distinct from t.name)
    returning 1
  )
  select count(*)::int from updated
$$;
