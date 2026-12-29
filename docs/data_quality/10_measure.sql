-- video_product_codes は 2026-12-29 に削除したので、この表を使うクエリはもう実行できない。
-- 10_deepdive.md の実測に使ったクエリ（読み取りのみ）。全体を読み取り専用のトランザクションで流す。
begin transaction read only;
\echo ## videos
select source, count(*), count(delisted_at) delisted, max(created_at)::date, max(product_released_at)::date,
 count(*) filter (where coalesce(sample_video_url,'')='') no_sample,
 count(*) filter (where price is null or price=0) no_price,
 count(*) filter (where coalesce(duration_seconds,0)<=0) no_dur,
 count(*) filter (where coalesce(jsonb_array_length(to_jsonb(image_urls)),0)=0) no_img,
 count(*) filter (where coalesce(director,'') in ('','----')) no_director
from videos group by 1 order by 1;
select 'released_future', count(*) from videos where product_released_at > now()+interval '1 day';
select 'month', to_char(product_released_at,'YYYY-MM'), count(*) filter (where source='FANZA'), count(*) filter (where source='FANZA_AMATEUR'), count(*) filter (where source='MGS') from videos where product_released_at>='2025-01-01' group by 2 order by 2;
select 'runs', source, status, count(*), min(release_date), max(release_date) from ingestion_ops.date_runs group by 2,3 order by 2,3;
\echo ## performers
select count(*) total, count(*) filter (where fanza_actress_id is null) no_fid, count(merged_into) merged, count(*) filter (where coalesce(ruby,'')='') no_ruby, count(*) filter (where coalesce(image_url,'')='') no_image, count(*) filter (where is_overseas) overseas from performers;
with u as (select p.*, exists(select 1 from video_performers v where v.performer_id=p.id) used from performers p)
select 'noid_used', count(*) filter (where fanza_actress_id is null and used), 'noid_agejob', count(*) filter (where fanza_actress_id is null and used and name ~ '([0-9０-９]+ ?(歳|才)|[0-9]{2}$)'), 'id_unused', count(*) filter (where fanza_actress_id is not null and not used), 'noid_links', (select count(*) from video_performers v join performers p on p.id=v.performer_id where p.fanza_actress_id is null) from u;
select 'noid_samename', count(*) from performers a where fanza_actress_id is null and exists(select 1 from performers b where b.fanza_actress_id is not null and b.name=a.name);
with g as (select regexp_replace(normalize(name,NFKC),'\s','','g') k, count(*) n, count(distinct fanza_actress_id) ids from performers where fanza_actress_id is not null group by 1 having count(*)>1) select 'dup_name_with_id', count(*), sum(n), count(*) filter (where ids<n) from g;
select 'dup_fid', count(*) from (select fanza_actress_id from performers where fanza_actress_id is not null group by 1 having count(*)>1) x;
select 'video_without_shown_performer', source, count(*) filter (where not exists(select 1 from video_performers vp join performers p on p.id=vp.performer_id where vp.video_id=v.id and p.fanza_actress_id is not null)), count(*) from videos v group by 2 order by 2;
\echo ## maker_label_series
select a.f, v.source, count(*) filter (where a.x is null or btrim(a.x)='') empty, count(*) filter (where a.x ~ '^-+$') dashes, count(distinct a.x) kinds, count(*) from videos v cross join lateral (values ('maker',v.maker),('label',v.label),('series',v.series)) a(f,x) group by 1,2 order by 1,2;
with x as (select a.f, a.x, count(*) n from videos v cross join lateral (values ('maker',v.maker),('label',v.label),('series',v.series)) a(f,x) where btrim(coalesce(a.x,''))<>'' and a.x !~ '^-+$' group by 1,2),
g as (select f, lower(regexp_replace(normalize(x,NFKC),'[\s・･\.\-_/]','','g')) k, count(*) c, sum(n) n, (array_agg(x||' ('||n||')' order by n desc))[1:3] ex from x group by 1,2)
select 'variants', f, count(*) filter (where c>1) groups, sum(n) filter (where c>1) videos, count(*) total_keys, (array_agg(array_to_string(ex,' / ') order by n desc) filter (where c>1))[1:5] from g group by f order by f;
select 'catalog', kind, status, count(*) from catalog_entities group by 2,3 order by 2,3;
select 'stats', e.kind, count(*), count(*) filter (where s.video_count=0) zero, count(*) filter (where s.video_count between 1 and 2) le2, percentile_cont(0.5) within group (order by s.video_count), min(s.refreshed_at)::date, max(s.refreshed_at)::date, count(*) filter (where s.cover_video_id is null) from catalog_entities e left join catalog_stats s on s.entity_id=e.id group by 2;
\echo ## ids
select source, count(*), count(distinct external_id), count(*) filter (where coalesce(maker_code,'')=''), count(*) filter (where coalesce(distribution_code,'')='') from videos group by 1 order by 1;
select 'shape', source, shape, c, ex from (select source, regexp_replace(regexp_replace(external_id,'[A-Za-z]+','A','g'),'[0-9]+','9','g') shape, count(*) c, min(external_id) ex, row_number() over (partition by source order by count(*) desc) r from videos group by 1,2) s where r<=6 order by source, c desc;
select 'codes', v.source, p.kind, p.rule, count(*), count(p.code), count(p.official_confirmed_at), count(p.dvd_content_id) from video_product_codes p join videos v on v.id=p.video_id group by 2,3,4 order by 2,5 desc;
with d as (select v.source, p.code, count(*) n, count(distinct v.title) t from video_product_codes p join videos v on v.id=p.video_id where p.code is not null group by 1,2 having count(*)>1) select 'dup_code', source, count(*), sum(n), max(n) from d group by 2;
select 'codefmt_odd', count(*), (array_agg(code))[1:5] from video_product_codes where code !~ '^[0-9]*[A-Z]+-[0-9]+[A-Z]?$';
select 'code_cov', v.source, count(*), count(p.code), count(p.official_confirmed_at) from videos v left join video_product_codes p on p.video_id=v.id group by 2 order by 2;
with d as (select v.source, p.code, count(*) n from video_product_codes p join videos v on v.id=p.video_id where p.code is not null group by 1,2 having count(*)>1) select 'dup_code', source, count(*), sum(n), max(n), (array_agg(code order by n desc))[1:5] from d group by 2;
select 'codefmt_odd', count(*), (array_agg(code))[1:8] from video_product_codes where code !~ '^[0-9]*[A-Z]+-[0-9]+[A-Z]?$';
with x as (select kind, lower(regexp_replace(normalize(name,NFKC),'[\s・･\.\-_/]','','g')) k, count(*) c, array_agg(name||' ('||coalesce(s.video_count,0)||')' order by s.video_count desc) n from catalog_entities e left join catalog_stats s on s.entity_id=e.id group by 1,2 having count(*)>1) select 'catalog_dup_pages', kind, count(*), sum(c), (array_agg(array_to_string(n,' / ')))[1:8] from x group by 2;
select 'catalog_key_sample', kind, key, maker_key, name from catalog_entities where kind='series' limit 4;
with s as (select series, count(distinct maker) m from videos where coalesce(series,'')<>'' group by 1) select 'series_multi_maker', count(*) filter (where m>1), count(*), (array_agg(series order by m desc))[1:6] from s;
with s as (select series, count(*) n from videos where coalesce(series,'')<>'' group by 1) select 'series_size', count(*), count(*) filter (where n=1), count(*) filter (where n>=10) from s;
with m as (select regexp_replace(normalize(name,NFKC),'\s','','g') k from performers where fanza_actress_id is not null) select 'noid_norm_match', count(*) from performers p where p.fanza_actress_id is null and regexp_replace(normalize(p.name,NFKC),'\s','','g') in (select k from m);
select 'noid_sample', (array_agg(name))[1:10] from (select name from performers p where fanza_actress_id is null order by (select count(*) from video_performers v where v.performer_id=p.id) desc limit 10) t;
select 'ruby_shown', count(*), count(*) filter (where coalesce(ruby,'')=''), count(*) filter (where coalesce(image_url,'')='') from performers p where fanza_actress_id is not null and merged_into is null and exists(select 1 from video_performers v where v.performer_id=p.id);
with have as (select distinct source, product_released_at::date d from videos where product_released_at>='2026-09-07'),
ok as (select distinct source, release_date d from ingestion_ops.date_runs where status='success'),
days as (select d::date d, s from generate_series('2026-09-07'::date,'2026-12-27','1 day') d cross join (values ('FANZA'),('FANZA_AMATEUR')) x(s))
select 'missing_days', days.s, count(*) total, count(*) filter (where ok.d is null) no_success, count(*) filter (where have.d is null) no_videos from days left join ok on ok.source=days.s and ok.d=days.d left join have on have.source=days.s and have.d=days.d group by 2;
with t as (select source, title, count(*) n from videos group by 1,2 having count(*)>1) select 'dup_title', source, count(*), sum(n) from t group by 2;
select 'no_tag', source, count(*) from videos v where not exists(select 1 from video_tags t where t.video_id=v.id) group by 2;
select 'embed', source, count(*), count(e.video_id) from videos v left join video_embeddings e on e.video_id=v.id group by 2;
select 'avail', count(*), min(checked_at)::date, max(checked_at)::date from video_availability;
select 'dupcode_ex', p.code, p.kind, v.external_id, v.maker, left(v.title,24) from video_product_codes p join videos v on v.id=p.video_id where p.code in ('ID-033','ID-016') order by p.code, v.external_id limit 8;
with c as (select p.code, p.kind, p.dvd_content_id, v.external_id, v.title, v.maker, coalesce(substring(v.external_id from '^h_([0-9]+)'), substring(v.external_id from '^([0-9]+)')) pre, substring(v.external_id from '^(h_)') h from video_product_codes p join videos v on v.id=p.video_id)
select 'prefix_len', case when h is not null then 'h_' else coalesce(length(pre),0)::text end, count(*), count(*) filter (where kind='official'), (array_agg(external_id||'>'||code||'>'||coalesce(dvd_content_id,'')))[1:3] from c group by 2 order by 2;
select 'dvdid_shared', count(*), sum(n), max(n) from (select dvd_content_id, count(*) n from video_product_codes group by 1 having count(*)>1) x;
select 'dup_dvd', p.code, v.external_id, p.dvd_content_id from video_product_codes p join videos v on v.id=p.video_id where p.code in ('ID-016','DOKI-023','ID-028','NVH-001') order by p.code, v.external_id limit 14;
select 'code_shared_dvd', count(*), sum(n), count(*) filter (where d=1) one_dvd, sum(n) filter (where d=1) from (select code, count(*) n, count(distinct dvd_content_id) d from video_product_codes group by 1 having count(*)>1) x;
select 'rank', r.source, count(*), count(r.video_id) resolved, count(*) filter (where v.sample_video_url is null or v.sample_video_url='') no_sample, count(*) filter (where v.id is not null and not v.has_performer) no_perf, count(p.code) with_code, max(r.updated_at)::date from fanza_rankings r left join videos v on v.id=r.video_id left join video_product_codes p on p.video_id=v.id group by 2;
select 'noperf_year', extract(year from product_released_at)::int y, count(*), count(*) filter (where not has_performer) from videos where source='FANZA' and product_released_at>='2022-01-01' group by 2 order by 2;
select 'noid_src', v.source, count(distinct p.id), count(*), max(v.created_at)::date, count(*) filter (where v.created_at>'2026-09-01') recent from performers p join video_performers vp on vp.performer_id=p.id join videos v on v.id=vp.video_id where p.fanza_actress_id is null group by 2;
select 'series_blank_recent', source, count(*), count(*) filter (where coalesce(series,'')='') from videos where product_released_at>='2026-01-01' group by 2;
with m as (select lower(regexp_replace(normalize(title,NFKC),'[\s!?・、。…]','','g')) k, min(regexp_replace(upper(regexp_replace(external_id,'^mgs_[0-9]*','')),'-0+([0-9])','-\1')) code, count(*) n from videos where source='mgs' group by 1),
f as (select lower(regexp_replace(normalize(v.title,NFKC),'[\s!?・、。…]','','g')) k, regexp_replace(p.code,'-0+([0-9])','-\1') code, v.external_id, case when v.external_id ~ '^[0-9]{4,}' then '4桁以上' else 'その他' end g from video_product_codes p join videos v on v.id=p.video_id)
select 'mgs_check', f.g, count(*) pairs, count(*) filter (where f.code=m.code) same, (array_agg(f.external_id||' '||f.code||' / '||m.code) filter (where f.code<>m.code))[1:8] from f join m using(k) where m.n=1 and length(f.k)>=15 group by 2;
with d as (select code from video_product_codes group by 1 having count(*)>1) select 'dup_shown', count(*), count(*) filter (where ('x'||substr(p.video_id::text,1,1))::bit(4)::int % 2 = 0) from video_product_codes p join d using(code);
select 'prefix4_code_letters', count(*), count(distinct substring(p.code from '^[A-Z]+')), count(distinct v.maker) from video_product_codes p join videos v on v.id=p.video_id where v.external_id ~ '^[0-9]{4,}';
select 'runs', source, release_date, status, fetched, succeeded, round(extract(epoch from finished_at-started_at)/60) from ingestion_ops.date_runs order by started_at;
with m as (select lower(regexp_replace(normalize(title,NFKC),'[\s!?・、。…]','','g')) k, min(regexp_replace(upper(regexp_replace(external_id,'^mgs_[0-9]*','')),'-0+([0-9])','-\1')) code, count(*) n from videos where source='mgs' group by 1),
f as (select lower(regexp_replace(normalize(v.title,NFKC),'[\s!?・、。…]','','g')) k, regexp_replace(p.code,'-0+([0-9])','-\1') code, v.external_id, p.kind from video_product_codes p join videos v on v.id=p.video_id)
, j as (select split_part(f.code,'-',1) letters, f.external_id, f.code fc, m.code mc, f.kind from f join m using(k) where m.n=1 and length(f.k)>=15 and f.code<>m.code)
select 'mm', letters, count(*), min(external_id||' '||fc||' / '||mc), count(*) over() from j group by 2 order by 3 desc limit 15;
with d as (select code from video_product_codes group by 1 having count(*)>1),
x as (select p.video_id, p.kind, d.code is not null dup, (v.external_id ~ '^(165cd|55t)0[0-9]{5}$') split from video_product_codes p join videos v on v.id=p.video_id left join d on d.code=p.code)
select 'bad', count(*) filter (where dup) dup, count(*) filter (where split) split, count(*) filter (where dup or split) either_, count(*) filter (where (dup or split) and ('x'||substr(video_id::text,1,1))::bit(4)::int%2=0) shown, count(*) filter (where (dup or split) and kind='official') off from x;
select 'split_ex', v.external_id, p.code, left(v.title,20) from video_product_codes p join videos v on v.id=p.video_id where v.external_id ~ '^(165cd|55t)0[0-9]{5}$' limit 3;
with d as (select code from video_product_codes group by 1 having count(*)>1),
x as (select p.video_id, d.code is not null dup, (v.external_id ~ '^(165cd|55t)0[0-9]{5}$') split, (v.external_id ~ '^55[0-9]{2}id[0-9]+$') tma from video_product_codes p join videos v on v.id=p.video_id left join d on d.code=p.code)
select 'tma', count(*) filter (where tma) tma_all, count(*) filter (where tma and not dup) tma_nodup, count(*) filter (where dup or split or tma) total, count(*) filter (where (dup or split or tma) and ('x'||substr(video_id::text,1,1))::bit(4)::int%2=0) shown from x;
rollback;
