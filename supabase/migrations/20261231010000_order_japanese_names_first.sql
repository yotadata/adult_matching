-- 女優一覧の各行で、漢字・ひらがなを含む名前を先に並べる（docs/features/performer_list.md）。
drop materialized view public.listed_performers;
create materialized view public.listed_performers as
  with base as (
    select p.id, p.name,
      public.kana_normalize(p.ruby) as ruby_key,
      public.kana_normalize(p.name) as name_key
    from public.performers p
    where p.fanza_actress_id is not null
      and exists (select 1 from public.video_performers vp where vp.performer_id = p.id)
  ), folded as (
    -- 五十音順では濁点・半濁点・小書き文字を区別せず、長音や記号は読み飛ばす
    select b.*, regexp_replace(translate(
        case when ruby_key ~ '^[ぁ-ゖ]' then ruby_key when name_key ~ '^[ぁ-ゖ]' then name_key end,
        'ぁぃぅぇぉがぎぐげござじずぜぞだぢっづでどばぱびぴぶぷべぺぼぽゃゅょゎゔゕゖ',
        'あいうえおかきくけこさしすせそたちつつてとははひひふふへへほほやゆよわうかけ'
      ), '[^ぁ-ゖ一-龠々]', '', 'g') as kana
    from base b
  )
  select id, name,
    case
      when kana ~ '^[あいうえお]' then 1
      when kana ~ '^[かきくけこ]' then 2
      when kana ~ '^[さしすせそ]' then 3
      when kana ~ '^[たちつてと]' then 4
      when kana ~ '^[なにぬねの]' then 5
      when kana ~ '^[はひふへほ]' then 6
      when kana ~ '^[まみむめも]' then 7
      when kana ~ '^[やゆよ]' then 8
      when kana ~ '^[らりるれろ]' then 9
      when kana ~ '^[わゐゑをん]' then 10
      else 11
    end as row_order,
    -- 読みが無い行は、漢字・英数字で始まる名前を先に、記号で始まる名前を最後にする
    -- 先頭の 1 文字: 漢字・ひらがなを含む名前は 0、カタカナや英字だけの名前と、読みが無く記号で始まる名前は 1
    (case when name ~ '[ぁ-ゖ一-龠々]' and (kana is not null or name_key ~ '^[a-z0-9一-龠々]') then '0' else '1' end
      || coalesce(kana, case when name_key ~ '^[a-z0-9一-龠々]' then '1' else '2' end || name_key)) collate "C" as sort_key,
    name_key || ' ' || ruby_key as search_key
  from folded;
create unique index listed_performers_id_idx on public.listed_performers (id);
create index listed_performers_name_idx on public.listed_performers (name, id);
create index listed_performers_order_idx on public.listed_performers (row_order, sort_key, name, id);
grant select on public.listed_performers to anon, authenticated, service_role;
