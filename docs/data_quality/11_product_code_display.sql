-- 方針の案どおりに表示した場合に、品番が出る作品数を数える。本番の表は読むだけ。作るのは一時テーブルだけ
-- 出す条件: 公式のメーカー品番がある、または FANZA の確かめた形（ai・re で始まるものを除く）か h_1724、または MGS の品番欄
\pset footer off
set statement_timeout = '110s';
create temp table vr as
  select distinct vt.video_id from public.video_tags vt join public.tags t on t.id = vt.tag_id
  where t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR');
create temp table official as
  select distinct video_id from public.video_identifiers where id_type = 'maker' and edition = 'DVD';
create temp table w as
  select v.id, v.source, v.maker_code, lower(v.external_id) as ext,
         regexp_match(lower(v.external_id), '^(h_[0-9]+|[0-9]+)?([a-z]+)([0-9]+)([a-z]{0,3})$') as p
  from public.videos v
  where v.delisted_at is null and v.id not in (select video_id from vr);
set default_transaction_read_only = on;
begin;
with c as (
  select id, source,
    case
      when source = 'mgs' then maker_code ~ '^[0-9]*[A-Z][0-9A-Z]*(-[0-9A-Z]+){1,2}$'
      when id in (select video_id from official) then true
      when source <> 'FANZA' then false
      when ext ~ '^h_1724[a-z][0-9]{3}[a-z][0-9]+$' then true
      when p is null or p[2] ~ '^(ai|re)' or (p[2] = 'j' and p[3] ~ '^99') then false
      when length(p[3]) = 5 and p[4] = '' then p[1] is not null or p[3] like '00%'
      when length(p[3]) = 5 and p[3] like '00%' then p[1] is not null
      when length(p[3]) = 6 and p[4] = '' then (p[1] ~ '^[0-9]+$' and p[3] like '0%') or (p[1] like 'h\_%' and p[3] like '00%')
      else false
    end as shown
  from w)
select coalesce(source, '合計') as source, count(*) as works,
       count(*) filter (where shown) as with_code,
       round(100.0 * count(*) filter (where shown) / count(*), 1) as pct,
       count(*) filter (where shown and ('x' || substr(id::text, 1, 1))::bit(4)::int % 2 = 0) as shown_in_half
from c group by rollup (source) order by source nulls last;
rollback;
