-- 女優一覧の各行で、日本人を先、海外の女優を後ろに並べる（docs/features/performer_list.md）。
-- is_overseas は手作業の指定。null なら自動判定する
alter table public.performers add column if not exists is_overseas boolean;

-- 漢字名でジャンルの条件に当たる人のうち、海外扱いと決めた 19 人
update public.performers set is_overseas = true where id in (
  'ec28b497-628d-42b3-81fb-81242a29b2f7', -- メロディー・雛・マークス
  'dc9abd3e-3a67-44f4-9c3c-415e95759443', -- ミア・楓・キャメロン（ミア・マルコヴァ）
  'e1f61fc1-0e20-4432-b73b-df62a9d82a27', -- エル・花撫・マイヤー
  '9d4b1cae-a602-4cd8-ba03-53461cfa34a2', -- キャンディ・雛・パークス
  '47b510bf-3167-4e89-96b6-62f0210f9494', -- サンディー・雛・パークス
  '15db4342-98c1-4066-b10f-9898f40ae001', -- シンディー・雛・パークス
  '74217bd2-f11c-4b14-b695-432542414e34', -- キアラ・沙耶香・キンスキー
  '68c7cc33-9001-435e-b458-06cbe724a34b', -- マリア・螢子・エマニエル
  '9d6ca8e8-3b4f-48ef-81b3-ef7f434ae35a', -- 西園寺・フローレンス・遥香
  'cc929427-64cf-4a1e-83b4-d6b0eb13fd44', -- アリス・クリスティーン・岡村
  '1ff6996f-a5b7-48a3-b3a0-342141cec63f', -- オリヴィア・薫・ルローニ
  '709324fd-949b-4329-8c08-95131473fd02', -- ジョニー・へネシー
  'b8b5301f-d8cd-436f-bb4c-ccaa48590743', -- ティファニー ひばり フォックス
  'c856cfdc-c8cf-48d3-b80d-c07e2a5cd738', -- 周思雨
  '271186dc-1b47-4039-9faa-6f858cfa0ba9', -- 林美玲
  '8940fbbe-a6c7-47c1-97b7-82573a903ca1', -- 王玲
  'a55a8065-2f6d-419e-a58a-2c31a8a4aec2', -- 陳美恵
  '11ef609b-0185-431e-8fa2-b17ef9c1268e', -- 絵麗奈
  '7afddcc5-0b0c-40b3-ae58-01a90dc61078' -- 齋齋いつき
);

drop materialized view public.listed_performers;
create materialized view public.listed_performers as
  with overseas_videos as (
    select distinct vt.video_id from public.video_tags vt join public.tags t on t.id = vt.tag_id
    where t.name in ('洋ピン・海外輸入', '白人女優', 'アジア女優')
  ), tagged as (
    -- 該当する作品が 1 本でもある人だけ、全作品数を数える
    select vp.performer_id, count(*) as hits
    from public.video_performers vp join overseas_videos o on o.video_id = vp.video_id
    group by vp.performer_id
  ), tagged_overseas as (
    select t.performer_id from tagged t
    join public.video_performers vp on vp.performer_id = t.performer_id
    group by t.performer_id, t.hits
    having t.hits * 2 >= count(*)
  ), base as (
    select p.id, p.name,
      -- 手作業の指定を優先する。指定が無ければ、漢字・ひらがなを含まない名前だけをジャンルで判定する
      coalesce(p.is_overseas, p.name !~ '[ぁ-ゖ一-龠々]'
        and exists (select 1 from tagged_overseas o where o.performer_id = p.id)) as overseas,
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
    -- 先頭の 1 文字: 日本人は 0、海外は 1、読みが無く記号で始まる名前は 2。
    -- 読みが無い名前の中では、漢字・かなを含むものを英字より先にする
    (case
      when kana is null and name_key !~ '^[a-z0-9ぁ-ゖ一-龠々]' then '2'
      when overseas then '1'
      else '0'
    end || coalesce(kana, case when name ~ '[ぁ-ゖ一-龠々]' then '1' else '2' end || name_key)) collate "C" as sort_key,
    name_key || ' ' || ruby_key as search_key
  from folded;
create unique index listed_performers_id_idx on public.listed_performers (id);
create index listed_performers_name_idx on public.listed_performers (name, id);
create index listed_performers_order_idx on public.listed_performers (row_order, sort_key, name, id);
grant select on public.listed_performers to anon, authenticated, service_role;
