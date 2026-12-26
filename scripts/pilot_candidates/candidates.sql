-- メーカー・シリーズのパイロット候補。:imp は「'接頭辞:回数 ...'」の文字列。読み取りだけ
\pset footer off
with imp as materialized (
  select split_part(x, ':', 1) p, split_part(x, ':', 2)::int n from unnest(string_to_array(:'imp', ' ')) x
), hit as materialized (
  select v.id, sum(i.n) n from imp i
  join videos v on v.id between (rpad(i.p, 32, '0'))::uuid and (rpad(i.p, 32, 'f'))::uuid
  group by v.id
), vr as materialized (
  select vt.video_id from video_tags vt join tags t on t.id = vt.tag_id where t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')
), v as materialized (
  select v.id, v.source,
    regexp_replace(lower(normalize(v.maker, nfkc)), '\s', '', 'g') mk, v.maker,
    nullif(regexp_replace(lower(normalize(coalesce(v.series, ''), nfkc)), '\s', '', 'g'), '') sk, v.series,
    v.product_released_at > now() - interval '365 days' recent,
    (coalesce(v.thumbnail_url, '') <> '' and coalesce(v.product_url, '') <> '') listable,
    coalesce(v.sample_video_url, '') <> '' sample,
    h.n imp
  from videos v left join hit h on h.id = v.id
  where coalesce(v.maker, '') <> '' and v.source <> 'FANZA_ANIME'
    and not exists (select 1 from vr where vr.video_id = v.id)
), sm as materialized (
  -- 同じシリーズ名を使うメーカーの数
  select sk, count(distinct mk) n from v where sk is not null group by sk
), g as materialized (
  select 'maker' kind, mk key, ''::text mkey, max(maker) name, ''::text maker_name, count(*) works,
    count(*) filter (where recent) recent, coalesce(sum(imp), 0) imp, count(imp) imp_pages,
    round(100.0 * count(*) filter (where listable) / count(*)) listable_pct,
    round(100.0 * count(*) filter (where sample) / count(*)) sample_pct,
    count(distinct maker) spellings, string_agg(distinct source, '+') sources, 1::bigint makers_with_name
  from v group by mk
  union all
  select 'series', v.sk, v.mk, max(v.series), max(v.maker), count(*),
    count(*) filter (where recent), coalesce(sum(imp), 0), count(imp),
    round(100.0 * count(*) filter (where listable) / count(*)),
    round(100.0 * count(*) filter (where sample) / count(*)),
    count(distinct v.series), string_agg(distinct source, '+'),
    max(sm.n)
  from v join sm on sm.sk = v.sk where v.sk <> '----' group by v.sk, v.mk
), ok as materialized (
  -- 公開の品質条件。シリーズは一般名と、複数メーカーで使われる名前を除く。
  -- 盗撮・未成年を連想させる名前は、検索の入口にしない
  select * from g
  where works >= 20 and recent >= 1 and listable_pct >= 80 and char_length(key) >= 3
    and key !~ '(盗撮|隠し撮り|円光|援交|女子校|jk|ロリ|体育着|少女)'
    and (kind = 'maker' or (makers_with_name = 1 and key !~ '(best|ベスト|総集編|リマスター|作品集|コレクション|vr|福袋|セット)'))
), top as materialized (
  select *, row_number() over (partition by kind order by imp desc, recent desc, key) rank from ok
), picked as materialized (
  select * from top where rank <= case kind when 'maker' then 45 else 100 end
), perf as materialized (
  select p.kind, p.key, p.mkey, count(distinct vp.performer_id) performers
  from (
    select 'maker' kind, mk key, ''::text mkey, id from v
    union all
    select 'series', sk, mk, id from v where sk is not null
  ) m
  join picked p using (kind, key, mkey)
  join video_performers vp on vp.video_id = m.id
  group by 1, 2, 3
)
select p.kind, p.rank, p.name, p.maker_name, p.works, p.recent, p.imp, p.imp_pages, coalesce(f.performers, 0) performers,
  p.listable_pct, p.sample_pct, p.spellings, p.sources
from picked p left join perf f using (kind, key, mkey)
order by p.kind, p.rank;
