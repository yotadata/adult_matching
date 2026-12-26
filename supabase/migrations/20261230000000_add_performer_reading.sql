-- 女優一覧を読み仮名の五十音順にし、名前・読みで検索できるようにする（docs/features/performer_list.md）。
alter table public.performers add column if not exists ruby text;

-- 表記ゆれを揃える: 全角半角・大文字小文字・カタカナをひらがなに寄せ、空白を除く
create or replace function public.kana_normalize(t text) returns text
language sql immutable parallel safe as $$
  select regexp_replace(translate(
    lower(normalize(coalesce(t, ''), NFKC)),
    'ァアィイゥウェエォオカガキギクグケゲコゴサザシジスズセゼソゾタダチヂッツヅテデトドナニヌネノハバパヒビピフブプヘベペホボポマミムメモャヤュユョヨラリルレロヮワヰヱヲンヴヵヶ',
    'ぁあぃいぅうぇえぉおかがきぎくぐけげこごさざしじすずせぜそぞただちぢっつづてでとどなにぬねのはばぱひびぴふぶぷへべぺほぼぽまみむめもゃやゅゆょよらりるれろゎわゐゑをんゔゕゖ'
  ), '\s', '', 'g')
$$;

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
    (coalesce(kana, case when name_key ~ '^[a-z0-9一-龠々]' then '1' else '2' end || name_key)) collate "C" as sort_key,
    name_key || ' ' || ruby_key as search_key
  from folded;
create unique index listed_performers_id_idx on public.listed_performers (id);
create index listed_performers_name_idx on public.listed_performers (name, id);
create index listed_performers_order_idx on public.listed_performers (row_order, sort_key, name, id);
grant select on public.listed_performers to anon, authenticated, service_role;

-- 読みの取り込み用（scripts/backfill_performer_ruby）。items は [{"id": FANZA の女優 ID, "ruby": 読み}]
create or replace function public.set_performer_rubies(items jsonb) returns integer
language sql security definer set search_path = public as $$
  with updated as (
    update performers p set ruby = i.ruby
    from jsonb_to_recordset(items) as i(id text, ruby text)
    where p.fanza_actress_id = i.id and i.ruby <> '' and p.ruby is distinct from i.ruby
    returning 1
  )
  select count(*)::int from updated
$$;

create or replace function public.refresh_listed_performers() returns void
language sql security definer set search_path = public as $$
  refresh materialized view concurrently public.listed_performers
$$;

revoke execute on function public.set_performer_rubies(jsonb), public.refresh_listed_performers() from public, anon, authenticated;
grant execute on function public.set_performer_rubies(jsonb), public.refresh_listed_performers() to service_role;
