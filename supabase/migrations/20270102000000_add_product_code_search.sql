-- 配信品番から読んだ品番で、サイト内検索と作品詳細の表示ができるようにする。
-- 読んだ値は表に保存しない（式の索引だけを持つ）。根拠: docs/data_quality/11_product_code_search.md
set statement_timeout = 0;

-- 品番らしい 1 語を、照合用の形（英字-番号[末尾の英字]、番号は先頭の 0 なし）にする。品番でなければ null
create function public.product_code_key(p_word text) returns text
language sql immutable parallel safe as $$
  select case
    when w ~ '^[A-Z][0-9]{3}-[A-Z][0-9]+$'
      then regexp_replace(w, '^([A-Z][0-9]{3})-([A-Z])0*([0-9]+)$', '\1-\2-\3')
    when w ~ '^[0-9]*[A-Z]+[0-9]*-[0-9]+[A-Z]{0,3}$'
      then regexp_replace(w, '^[0-9]*([A-Z]+[0-9]*)-0*([0-9]+)([A-Z]{0,3})$', '\1-\2\3')
    -- ハイフンなしは、英字 2 文字以上と数字 2 桁以上に限る（「S1」などのメーカー名を品番とみなさない）
    when w ~ '^[0-9]*[A-Z]{2,}[0-9]{2,}[A-Z]{0,3}$'
      then regexp_replace(w, '^[0-9]*([A-Z]{2,}?)0*([1-9][0-9]*|0)([A-Z]{0,3})$', '\1-\2\3')
  end
  from (select translate(upper(normalize(p_word, NFKC)), '‐−–', '---') as w) x
$$;

-- 作品が当たる品番。末尾の英字がある作品は、末尾なしと末尾ありの両方
create function public.product_code_keys(p_source text, p_external_id text, p_maker_code text) returns text[]
language sql immutable parallel safe as $$
  select case
    when p_source = 'mgs' then (
      select case when k is null then '{}'::text[]
        else array[k, regexp_replace(k, '([0-9])[A-Z]{1,3}$', '\1')] end
      from (select public.product_code_key(p_maker_code) as k) x)
    when p_source in ('FANZA', 'FANZA_AMATEUR') then (
      select case
        when h is not null then array[upper(h[1]) || '-' || upper(h[2]) || '-' || h[3]]
        when p is null then '{}'::text[]
        else array[series || '-' || num, series || '-' || num || upper(p[3])]
      end
      from (
        select h, p,
          upper(p[1]) || case when length(p[2]) = 7 or (p[1] = 'j' and p[2] ~ '^99[0-9]{3}$')
            then left(p[2], 2) else '' end as series,
          coalesce(nullif(ltrim(case when length(p[2]) = 7 or (p[1] = 'j' and p[2] ~ '^99[0-9]{3}$')
            then substr(p[2], 3) else p[2] end, '0'), ''), '0') as num
        from (
          select regexp_match(lower(p_external_id), '^h_1724([a-z][0-9]{3})([a-z])0*([0-9]+)$') as h,
                 regexp_match(lower(p_external_id), '^(?:h_[0-9]+|[0-9]+)?([a-z]+)([0-9]+)([a-z]{0,3})$') as p
        ) m
      ) s)
    else '{}'::text[]
  end
$$;

create index videos_product_code_keys_idx on public.videos
  using gin (public.product_code_keys(source, external_id, maker_code));
-- 式の索引の統計は、analyze するまで作られない
analyze public.videos;

-- 検索の 1 語に品番が一致する作品。読んだ品番のほか、番号の表の値（公式の品番、配信品番そのもの）も見る
create function public.find_videos_by_code(p_word text) returns uuid[]
language sql stable as $$
  with w as (
    select public.product_code_key(p_word) as k,
           translate(upper(normalize(p_word, NFKC)), '-‐−–', '') as exact
  )
  select array(
    select x.id from (
      select v.id from w join public.videos v
        on public.product_code_keys(v.source, v.external_id, v.maker_code) && array[w.k]
      where w.k is not null
      union
      select i.video_id from w join public.video_identifiers i on i.search_key = w.exact
      where w.exact ~ '^[0-9A-Z_]*([A-Z][0-9]|[0-9][A-Z])[0-9A-Z_]*$'
    ) x limit 500)
$$;
revoke all on function public.find_videos_by_code(text) from public, anon, authenticated;

-- 作品詳細に出す品番。出せる根拠がなければ null。
-- MGS は、先頭の数字を除いた形が FANZA の同じ作品（再生時間の差が 3 分以内）にあるときだけ返す
create function public.video_display_code(p_video_id uuid) returns text
language sql stable security definer set search_path = '' as $$
  select case
    when v.source = 'mgs' then (
      select regexp_replace(v.maker_code, '^[0-9]+', '')
      where v.maker_code ~ '^[0-9]+[A-Z]+-[0-9]+[A-Z]{0,3}$'
        and exists (
          select 1 from public.videos f
          where public.product_code_keys(f.source, f.external_id, f.maker_code)
                  operator(pg_catalog.&&) array[public.product_code_key(v.maker_code)]
            and f.source = 'FANZA' and abs(f.duration_seconds - v.duration_seconds) <= 180))
    else coalesce(
      -- 公式サイトはハイフンなしで書くので、英字と数字の間に足す
      (select regexp_replace(i.value, '^([A-Z]+)([0-9]+)$', '\1-\2') from public.video_identifiers i
       where i.video_id = v.id and i.id_type = 'maker' and i.edition = 'DVD' order by i.value limit 1),
      -- 配信品番から読むのは、答え合わせで一致を確かめた形だけ
      (select case
         when h is not null then upper(h[1]) || '-' || upper(h[2]) || lpad(h[3], greatest(2, length(h[3])), '0')
         when p[2] ~ '^(ai|re)' or (p[2] = 'j' and p[3] ~ '^99') then null
         when (length(p[3]) = 5 and p[4] = '' and (p[1] is not null or p[3] like '00%'))
           or (length(p[3]) = 5 and p[3] like '00%' and p[1] is not null)
           or (length(p[3]) = 6 and p[4] = ''
               and ((p[1] ~ '^[0-9]+$' and p[3] like '0%') or (p[1] like 'h\_%' and p[3] like '00%')))
         then upper(p[2]) || '-' || lpad(p[3]::numeric::text, greatest(3, length(p[3]::numeric::text)), '0') || p[4]
       end
       from (
         select regexp_match(lower(v.external_id), '^h_1724([a-z][0-9]{3})([a-z])0*([0-9]+)$') as h,
                regexp_match(lower(v.external_id), '^(h_[0-9]+|[0-9]+)?([a-z]+)([0-9]+)([a-z]{0,3})$') as p
       ) m
       where v.source = 'FANZA'))
  end
  from public.videos v where v.id = p_video_id
$$;
grant execute on function public.video_display_code(uuid) to anon, authenticated;

-- 検索の語ごとに、品番が一致する作品を足す。
-- 本番の定義はリポジトリと違う可能性があるため、関数を書き直さず現在の定義を置き換える。
-- 置き換える箇所が無ければ適用を失敗させる
do $migration$
declare
  fn record;
  definition text;
  changed text;
  hits integer := 0;
begin
  for fn in
    select p.oid from pg_proc p where p.pronamespace = 'public'::regnamespace and p.proname = 'explore_videos'
  loop
    -- 足す関数は公開ロールに実行させないので、invoker のままだとキーワード検索がすべて失敗する
    if not (select p.prosecdef from pg_proc p where p.oid = fn.oid) then
      raise exception 'explore_videos が SECURITY DEFINER ではありません';
    end if;
    definition := pg_get_functiondef(fn.oid);
    changed := replace(definition, 'v_keyword := v_keyword || format(',
      E'v_videos := nullif(coalesce(v_videos, ''{}'') || public.find_videos_by_code(v_word), ''{}'');\n        v_keyword := v_keyword || format(');
    if changed = definition then raise exception 'explore_videos のキーワード条件が見つかりません'; end if;
    execute changed;
    hits := hits + 1;
  end loop;
  if hits = 0 then
    raise exception 'explore_videos がありません';
  end if;
end $migration$;

reset statement_timeout;
