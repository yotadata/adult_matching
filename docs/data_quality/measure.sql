-- データ品質の実測クエリ（2026-12-26 の評価で使用）
-- 読み取り専用。本番では営業時間外に、次のように読み取り専用トランザクションで実行する。
--   psql -X -v ON_ERROR_STOP=1 -f docs/data_quality/measure.sql
-- videos を複数回全走査するため、定期監視にはこのまま組み込まず、指標ごとに分けて使う。
BEGIN READ ONLY;
SET LOCAL statement_timeout = '25s';
SET LOCAL lock_timeout = '2s';
SET LOCAL work_mem = '16MB';

-- ===== c.sql =====
-- 作品の欠損率・形式（videos を1回走査）
select source, count(*) total,
 count(*) filter (where nullif(btrim(title),'') is null) no_title,
 count(*) filter (where nullif(external_id,'') is null) no_extid,
 count(*) filter (where thumbnail_url is null or thumbnail_url ilike '%now_printing%' or thumbnail_url ilike '%now%printing%') no_thumb,
 count(*) filter (where sample_video_url is null) no_sample,
 count(*) filter (where image_urls is null or cardinality(image_urls)=0) no_images,
 count(*) filter (where product_released_at is null) no_release,
 count(*) filter (where duration_seconds is null or duration_seconds<=0) no_duration,
 count(*) filter (where price is null) no_price,
 count(*) filter (where nullif(maker,'') is null) no_maker,
 count(*) filter (where nullif(label,'') is null) no_label,
 count(*) filter (where nullif(series,'') is null) no_series,
 count(*) filter (where nullif(director,'') is null) no_director,
 count(*) filter (where nullif(product_url,'') is null) no_producturl,
 count(*) filter (where nullif(affiliate_url,'') is null) no_affurl,
 count(*) filter (where nullif(maker_code,'') is null) no_makercode,
 count(*) filter (where nullif(distribution_code,'') is null) no_distcode,
 count(*) filter (where nullif(description,'') is null) no_desc
from public.videos group by source order by source;
select source, count(*) total,
 count(*) filter (where product_released_at > now()) future_release,
 count(*) filter (where product_released_at < '1980-01-01') very_old,
 count(*) filter (where duration_seconds > 24*3600) dur_gt_24h,
 count(*) filter (where duration_seconds < 60 and duration_seconds>0) dur_lt_60s,
 count(*) filter (where price<=0) price_le0,
 count(*) filter (where published_at is not null) has_published_at,
 min(created_at)::date, max(created_at)::date, min(product_released_at)::date, max(product_released_at)::date,
 count(*) filter (where created_at>=now()-interval '30 days') created30,
 percentile_cont(0.5) within group (order by extract(epoch from created_at-product_released_at)/86400) filter (where created_at>=now()-interval '30 days') lag_p50_days,
 percentile_cont(0.95) within group (order by extract(epoch from created_at-product_released_at)/86400) filter (where created_at>=now()-interval '30 days') lag_p95_days,
 count(*) filter (where affiliate_url like 'https://al.fanza.co.jp/%') aff_fanza_wrap
from public.videos group by source order by source;

-- ===== e.sql =====
-- 出演者
select count(*) total, count(*) filter (where fanza_actress_id is not null) with_fanza_id, count(*) filter (where nullif(ruby,'') is null and fanza_actress_id is not null) listed_no_ruby, count(*) filter (where fanza_actress_id is null) no_id, count(*) filter (where fanza_actress_id is not null and fanza_actress_id !~ '^[0-9]+$') bad_id from performers;
with x as (select regexp_replace(name,'[[:space:]　]','','g') k, count(*) c, count(distinct fanza_actress_id) ids, count(*) filter (where fanza_actress_id is null) noid from performers group by 1 having count(*)>1)
select count(*) dup_name_groups, sum(c) rows, count(*) filter (where ids>1) multi_fanza_id, count(*) filter (where noid>0 and ids>0) id_and_noid from x;
with x as (select btrim(regexp_replace(name,'[（(].*$','')) k, count(*) c from performers where fanza_actress_id is not null group by 1 having count(*)>1)
select count(*) base_name_collisions, sum(c) rows from x;
select count(*) filter (where name ~ '[（(].*[）)]') with_paren_alias, count(*) filter (where name ~ '^[0-9]+$') numeric_name from performers where fanza_actress_id is not null;
select count(*) orphan_performers, count(*) filter (where fanza_actress_id is not null) orphan_listed from performers p where not exists (select 1 from video_performers vp where vp.performer_id=p.id);
select p.fanza_actress_id is not null as is_listed_id, count(*) links, count(distinct vp.performer_id) performers from video_performers vp join performers p on p.id=vp.performer_id group by 1;
-- 出演者紐付けの充足（作品側）
select v.source, count(*) total, count(*) filter (where not has_performer) no_perf_flag,
 count(*) filter (where not exists (select 1 from video_performers vp join performers p on p.id=vp.performer_id where vp.video_id=v.id and p.fanza_actress_id is not null)) no_listed_performer,
 count(*) filter (where not exists (select 1 from video_tags t where t.video_id=v.id)) no_tags,
 count(*) filter (where has_performer is distinct from exists(select 1 from video_performers vp where vp.video_id=v.id)) flag_drift
from videos v group by 1 order by 1;

-- ===== f.sql =====
-- 旧定義（FANZA のみ。再生時間は分に切り捨てて比較）。件数の内訳は下の「条件ごとの候補数」を使う。
with r as (
 select source, id, md5(lower(regexp_replace(title,'[[:space:]　【】\[\]（）()]','','g'))) t, duration_seconds/60 d, product_released_at::date rd, maker,
  regexp_match(regexp_replace(case when source='mgs' then maker_code else external_id end,'^(h_[0-9]+)?[0-9_]*',''),'^([A-Za-z]{2,})-?0*([0-9]{1,7})(ai)?$','i') m
 from videos),
n as (select *, case when m is not null then upper(m[1])||'-'||(m[2]::numeric)::text||coalesce(upper(m[3]),'') end code from r),
kc as (select source, count(*) total, count(code) keyed from n group by 1),
p as (select m.id mid, f.id fid, m.code, m.t=f.t st, abs(m.d-f.d)<=2 sd, abs(m.rd-f.rd)<=14 nd, m.maker=f.maker sm
 from n m join n f on m.code=f.code and f.source='FANZA' where m.source='mgs')
select (select json_agg(kc) from kc)::text keyed, count(*) pairs, count(distinct mid) mgs_rows, count(distinct fid) fanza_rows,
 count(*) filter (where st) same_title, count(*) filter (where sd) same_dur, count(*) filter (where st or (sd and (sm or nd))) corroborated,
 count(*) filter (where not st and not coalesce(sd,false)) weak,
 (select count(*) from n where source='mgs' and code in (select code from n where source='mgs' group by code having count(*)>1)) mgs_key_dups,
 (select count(*) from n where source='FANZA' and code in (select code from n where source='FANZA' group by code having count(*)>1)) fanza_key_dups
from p;

-- ===== h.sql =====
-- タグ
select count(*) tags, count(*) filter (where tag_group_id is null) no_group, count(*) filter (where not exists (select 1 from video_tags vt where vt.tag_id=t.id)) unused from tags t;
select g.name, g.show_in_ui, g.use_for_training, count(t.id) from tag_groups g left join tags t on t.tag_group_id=g.id group by 1,2,3 order by 4 desc;
with x as (select lower(regexp_replace(translate(name,'　・･','  ・'),'[[:space:]・]','','g')) k, array_agg(name) n, count(*) c from tags group by 1 having count(*)>1) select count(*) groups, (array_agg(n::text))[1:8] from x;
with u as (select vt.tag_id, bool_or(v.source='mgs') m, bool_or(v.source<>'mgs') f, count(*) filter (where v.source='mgs') mc, count(*) filter (where v.source<>'mgs') fc from video_tags vt join videos v on v.id=vt.video_id group by 1)
select count(*) filter (where m and f) both_sources, count(*) filter (where m and not f) mgs_only, count(*) filter (where f and not m) fanza_only from u;
-- メーカー・レーベル・シリーズ
with mk as (select maker, bool_or(source='mgs') m, bool_or(source<>'mgs') f, count(*) c from videos where maker is not null group by 1)
select count(*) makers, count(*) filter (where m and f) both_src, count(*) filter (where m and not f) mgs_only, count(*) filter (where f and not m) fanza_only from mk;
with mk as (select distinct maker from videos where maker is not null), x as (select lower(regexp_replace(normalize(maker,NFKC),'[[:space:]・\-/]|（.*?）|\(.*?\)','','g')) k, array_agg(maker) n from mk group by 1 having count(*)>1) select count(*) variant_groups, (array_agg(n::text))[1:6] from x;
select source, count(distinct label) labels, count(distinct series) series, count(distinct director) directors, count(*) filter (where maker like '% / %') multi_maker, count(*) filter (where series ~ '^-+$' or label ~ '^-+$' or maker ~ '^-+$') dash_values from videos group by 1 order by 1;
-- 参照整合性（FK の無い派生テーブル）
select 'tag_video_order_orphan' k, count(*) from tag_video_order o where not exists (select 1 from video_tags vt where vt.video_id=o.video_id and vt.tag_id=o.tag_id)
union all select 'tag_video_order_missing', count(*) from video_tags vt where not exists (select 1 from tag_video_order o where o.video_id=vt.video_id and o.tag_id=vt.tag_id)
union all select 'perf_video_order_orphan', count(*) from performer_video_order o where not exists (select 1 from video_performers vp where vp.video_id=o.video_id and vp.performer_id=o.performer_id)
union all select 'perf_video_order_missing', count(*) from video_performers vp where not exists (select 1 from performer_video_order o where o.video_id=vp.video_id and o.performer_id=vp.performer_id);
select t.tag_id is not null, count(*) mismatch from tag_video_totals t join (select tag_id, count(*) c from video_tags group by 1) a on a.tag_id=t.tag_id where a.c<>t.video_count group by 1;
-- 埋め込み・ランキング・取り込み履歴
select v.source, count(*) total, count(e.video_id) with_emb, max(e.updated_at)::date from videos v left join video_embeddings e on e.video_id=v.id group by 1 order by 1;
select source, count(*), count(video_id) resolved, max(updated_at) from fanza_rankings group by 1;
select source, status, count(*), count(distinct release_date) days, min(release_date), max(release_date), sum(fetched) f, sum(failed) x, max(finished_at) from ingestion_ops.date_runs group by 1,2 order by 1,2;
select to_char(date_trunc('month',product_released_at),'YYYY-MM') mon, count(*) filter (where source='FANZA') fanza, count(*) filter (where source='FANZA_AMATEUR') ama, count(*) filter (where source='mgs') mgs from videos group by 1 order by 1;

-- ===== i.sql =====
-- 旧定義。割合の分母に値なしの組を含み、レーベルの ---- も値として扱う。食い違い率は下の「両方に値がある組」を使う。
-- 確度の高い MGS×FANZA 組（品番キー一致 かつ 題名一致 または 時間±2分かつ(メーカー一致 or 日付±14日)）の属性比較と相互補完
with r as (
 select source, id, md5(lower(regexp_replace(title,'[[:space:]　【】\[\]（）()]','','g'))) t, duration_seconds/60 d, product_released_at::date rd, maker, label, series, director, price, has_performer,
  regexp_match(regexp_replace(case when source='mgs' then maker_code else external_id end,'^(h_[0-9]+)?[0-9_]*',''),'^([A-Za-z]{2,})-?0*([0-9]{1,7})(ai)?$','i') m
 from videos where source in ('mgs','FANZA')),
n as (select *, upper(m[1])||'-'||(m[2]::numeric)::text||coalesce(upper(m[3]),'') code from r where m is not null),
p as materialized (select distinct on (m.id) m.id mid, f.id fid, m.t=f.t st, m.d md, f.d fd, m.rd mrd, f.rd frd, m.maker mm, f.maker fm, m.label ml, f.label fl, m.series ms, f.series fs, m.director fdm, f.director fdr, f.price fp
 from n m join n f on m.code=f.code and f.source='FANZA' where m.source='mgs' and (m.t=f.t or (abs(m.d-f.d)<=2 and (m.maker=f.maker or abs(m.rd-f.rd)<=14)))
 order by m.id, (m.t=f.t) desc, abs(m.rd-f.rd), f.id),
perf as (select p.mid, p.fid,
  array(select vp.performer_id from video_performers vp join performers x on x.id=vp.performer_id and x.fanza_actress_id is not null where vp.video_id=p.mid order by 1) a,
  array(select vp.performer_id from video_performers vp join performers x on x.id=vp.performer_id and x.fanza_actress_id is not null where vp.video_id=p.fid order by 1) b,
  array(select tag_id from video_tags where video_id=p.mid) ta, array(select tag_id from video_tags where video_id=p.fid) tb
  from p)
select count(*) pairs, count(distinct p.fid) fanza_side,
 count(*) filter (where not st) title_diff, count(*) filter (where abs(md-fd)>2) dur_diff_gt2, count(*) filter (where fd is null and md is not null) dur_fill_fanza,
 count(*) filter (where mrd<>frd) date_diff, count(*) filter (where abs(mrd-frd)>14) date_diff_gt14,
 count(*) filter (where mm<>fm) maker_str_diff, count(*) filter (where ml<>fl) label_str_diff, count(*) filter (where ms<>fs) series_str_diff,
 count(*) filter (where cardinality(a)=0 and cardinality(b)>0) perf_fill_mgs, count(*) filter (where cardinality(b)=0 and cardinality(a)>0) perf_fill_fanza,
 count(*) filter (where cardinality(a)>0 and cardinality(b)>0) perf_both, count(*) filter (where cardinality(a)>0 and cardinality(b)>0 and a<>b) perf_diff, count(*) filter (where cardinality(a)>0 and cardinality(b)>0 and not a&&b) perf_disjoint,
 round(avg(cardinality(ta)),1) tags_mgs, round(avg(cardinality(tb)),1) tags_fanza,
 round(avg(cardinality(array(select unnest(ta) union select unnest(tb)))),1) tags_union,
 count(*) filter (where ms is null and fs is not null) series_fill_mgs, count(*) filter (where (fs is null or fs~'^-+$') and ms is not null) series_fill_fanza,
 count(*) filter (where fdr is not null) director_fill_mgs
from p join perf using (mid,fid);

-- ===== j.sql =====
select source, count(*) filter (where maker~'^-+$') maker, count(*) filter (where label~'^-+$') label, count(*) filter (where series~'^-+$') series, count(*) filter (where director~'^-+$') director from videos where source='FANZA' group by 1;
select count(*) mgs_only_perf, count(*) filter (where name ~ '[0-9０-９]+歳|^[0-9]+$|大学生|会社員|OL|職業') looks_attr, count(*) filter (where exists (select 1 from performers q where q.fanza_actress_id is not null and q.name=p.name)) same_name_as_listed from performers p where fanza_actress_id is null;
select source, count(*) filter (where thumbnail_url ilike '%printing%') now_printing from videos group by 1;
select (product_released_at at time zone 'UTC')::date d, count(*) filter (where source='FANZA') f, count(*) filter (where source='FANZA_AMATEUR') a from videos where product_released_at>='2026-09-01' group by 1 order by 1;
select count(*) total_listed, count(*) filter (where fanza_actress_id is not null) from performers;
select to_regclass('public.video_availability') avail, (select count(*) from information_schema.columns where table_name='videos' and column_name in ('delisted_at','updated_at')) cols;

-- ===== l.sql =====
select count(*) filter (where has_performer or source in ('FANZA_AMATEUR','mgs')) feed_scope, count(*) filter (where sample_video_url is not null and source<>'FANZA_ANIME' and (has_performer or source in ('FANZA_AMATEUR','mgs'))) feed_eligible, count(*) total from videos;
select tablename, policyname, cmd, qual from pg_policies where tablename in ('videos','performers','tags','video_tags','video_performers') order by 1;
select jobid, status, count(*), max(start_time) from cron.job_run_details where start_time>now()-interval '14 days' group by 1,2 order by 1,2;
select calls, round(mean_exec_time) ms, left(regexp_replace(query,'\s+',' ','g'),60) from extensions.pg_stat_statements order by total_exec_time desc limit 5;

-- ===== 題名一致だけの組 =====
-- 正規化タイトルが一致する MGS×FANZA 組の裏付け
with n as (select source, md5(lower(regexp_replace(title,'[[:space:]　【】\[\]（）()]','','g'))) t, duration_seconds/60 d, product_released_at::date rd, maker, external_id from videos),
p as (select m.external_id me, f.external_id fe, m.t, abs(m.d-f.d) dd, abs(m.rd-f.rd) rdd, m.maker=f.maker same_maker from n m join n f on m.t=f.t and f.source='FANZA' where m.source='mgs')
select count(*) pairs, count(distinct me) mgs_rows, count(distinct fe) fanza_rows, count(*) filter (where dd<=2) dur2, count(*) filter (where rdd<=14) date14, count(*) filter (where same_maker) same_maker, count(*) filter (where same_maker and dd<=2) maker_dur from p;

-- ===== 条件ごとの候補数と曖昧な候補（NULL は unknown） =====
with r as (
 select id, source, md5(lower(regexp_replace(title,'[[:space:]　【】\[\]（）()]','','g'))) t, duration_seconds s, product_released_at::date rd,
  nullif(maker,'') maker, case when label ~ '^-+$' then null else nullif(label,'') end label, nullif(series,'') series,
  regexp_match(regexp_replace(case when source='mgs' then maker_code else external_id end,'^(h_[0-9]+)?[0-9_]*',''),'^([A-Za-z]{2,})-?0*([0-9]{1,7})(ai)?$','i') m
 from videos),
n as materialized (select id,source,t,s,rd,maker,label,series, upper(m[1])||'-'||(m[2]::numeric)::text||coalesce(upper(m[3]),'') code from r),
p as materialized (select m.id mid, f.id fid, f.source fsrc, m.t=f.t te,
  case when m.s is null or f.s is null then 'unknown' when abs(m.s-f.s)<=120 then 'le120' else 'gt120' end dur,
  case when m.maker is null or f.maker is null then 'unknown' when m.maker=f.maker then 'eq' else 'ne' end mk,
  case when m.rd is null or f.rd is null then 'unknown' when abs(m.rd-f.rd)<=14 then 'le14' else 'gt14' end dt
  from n m join n f on f.code=m.code and f.source<>'mgs' where m.source='mgs'),
q as materialized (select *, case when te then 'A' when dur='le120' and (mk='eq' or dt='le14') then 'B' else 'C' end tier from p)
select fsrc, tier, count(*) pairs, count(distinct mid) mgs_rows, count(distinct fid) other_rows from q group by rollup(fsrc,tier) order by 1,2;
with r as (
 select id, source, md5(lower(regexp_replace(title,'[[:space:]　【】\[\]（）()]','','g'))) t, duration_seconds s, product_released_at::date rd,
  nullif(maker,'') maker, case when label ~ '^-+$' then null else nullif(label,'') end label, nullif(series,'') series,
  regexp_match(regexp_replace(case when source='mgs' then maker_code else external_id end,'^(h_[0-9]+)?[0-9_]*',''),'^([A-Za-z]{2,})-?0*([0-9]{1,7})(ai)?$','i') m
 from videos),
n as materialized (select id,source,t,s,rd,maker,label,series, upper(m[1])||'-'||(m[2]::numeric)::text||coalesce(upper(m[3]),'') code from r),
p as materialized (select m.id mid, f.id fid, f.source fsrc, m.t=f.t te,
  case when m.s is null or f.s is null then 'unknown' when abs(m.s-f.s)<=120 then 'le120' else 'gt120' end dur,
  case when m.maker is null or f.maker is null then 'unknown' when m.maker=f.maker then 'eq' else 'ne' end mk,
  case when m.rd is null or f.rd is null then 'unknown' when abs(m.rd-f.rd)<=14 then 'le14' else 'gt14' end dt
  from n m join n f on f.code=m.code and f.source<>'mgs' where m.source='mgs'),
q as materialized (select *, case when te then 'A' when dur='le120' and (mk='eq' or dt='le14') then 'B' else 'C' end tier from p)
select fsrc, te title_eq, dur, mk maker, dt release, count(*) from q group by 1,2,3,4,5 order by 1,6 desc;
with r as (
 select id, source, md5(lower(regexp_replace(title,'[[:space:]　【】\[\]（）()]','','g'))) t, duration_seconds s, product_released_at::date rd,
  nullif(maker,'') maker, case when label ~ '^-+$' then null else nullif(label,'') end label, nullif(series,'') series,
  regexp_match(regexp_replace(case when source='mgs' then maker_code else external_id end,'^(h_[0-9]+)?[0-9_]*',''),'^([A-Za-z]{2,})-?0*([0-9]{1,7})(ai)?$','i') m
 from videos),
n as materialized (select id,source,t,s,rd,maker,label,series, upper(m[1])||'-'||(m[2]::numeric)::text||coalesce(upper(m[3]),'') code from r),
p as materialized (select m.id mid, f.id fid, f.source fsrc, m.t=f.t te,
  case when m.s is null or f.s is null then 'unknown' when abs(m.s-f.s)<=120 then 'le120' else 'gt120' end dur,
  case when m.maker is null or f.maker is null then 'unknown' when m.maker=f.maker then 'eq' else 'ne' end mk,
  case when m.rd is null or f.rd is null then 'unknown' when abs(m.rd-f.rd)<=14 then 'le14' else 'gt14' end dt
  from n m join n f on f.code=m.code and f.source<>'mgs' where m.source='mgs'),
q as materialized (select *, case when te then 'A' when dur='le120' and (mk='eq' or dt='le14') then 'B' else 'C' end tier from p),
s as (select tier, mid, fid from q where fsrc='FANZA'),
x as (select s.*, count(*) over (partition by mid) mc, count(*) over (partition by fid) fc from s),
ab as (select s.*, count(*) over (partition by mid) mc, count(*) over (partition by fid) fc from s where tier in ('A','B'))
select 'all_tiers' scope, tier, count(*) pairs, count(*) filter (where mc=1 and fc=1) one_to_one, count(*) filter (where mc>1) mgs_has_multi, count(*) filter (where fc>1) fanza_has_multi from x group by tier
union all select 'within_AB', tier, count(*), count(*) filter (where mc=1 and fc=1), count(*) filter (where mc>1), count(*) filter (where fc>1) from ab group by tier order by 1,2;

-- ===== 両方に値がある組を分母にした食い違い =====
with r as (
 select id, source, md5(lower(regexp_replace(title,'[[:space:]　【】\[\]（）()]','','g'))) t, duration_seconds s, product_released_at::date rd,
  nullif(maker,'') maker, case when label ~ '^-+$' then null else nullif(label,'') end label, nullif(series,'') series,
  regexp_match(regexp_replace(case when source='mgs' then maker_code else external_id end,'^(h_[0-9]+)?[0-9_]*',''),'^([A-Za-z]{2,})-?0*([0-9]{1,7})(ai)?$','i') m
 from videos),
n as materialized (select id,source,t,s,rd,maker,label,series, upper(m[1])||'-'||(m[2]::numeric)::text||coalesce(upper(m[3]),'') code from r),
p as materialized (select m.id mid, f.id fid, f.source fsrc, m.t=f.t te,
  case when m.s is null or f.s is null then 'unknown' when abs(m.s-f.s)<=120 then 'le120' else 'gt120' end dur,
  case when m.maker is null or f.maker is null then 'unknown' when m.maker=f.maker then 'eq' else 'ne' end mk,
  case when m.rd is null or f.rd is null then 'unknown' when abs(m.rd-f.rd)<=14 then 'le14' else 'gt14' end dt
  from n m join n f on f.code=m.code and f.source<>'mgs' where m.source='mgs'),
q as materialized (select *, case when te then 'A' when dur='le120' and (mk='eq' or dt='le14') then 'B' else 'C' end tier from p),
ab as (select *, count(*) over (partition by mid) mc, count(*) over (partition by fid) fc from q where fsrc='FANZA' and tier in ('A','B')),
one as (select ab.*, m.s ms, f.s fs, m.rd mrd, f.rd frd, m.maker mm, f.maker fm, m.label ml, f.label fl, m.series mse, f.series fse
  from ab join n m on m.id=ab.mid join n f on f.id=ab.fid where mc=1 and fc=1)
select count(*) pairs,
 count(*) filter (where ms is not null and fs is not null) dur_both, count(*) filter (where abs(ms-fs)>120) dur_gt120,
 count(*) filter (where mrd is not null and frd is not null) date_both, count(*) filter (where abs(mrd-frd)>14) date_gt14,
 count(*) filter (where mm is not null and fm is not null) maker_both, count(*) filter (where mm<>fm) maker_diff,
 count(*) filter (where ml is not null and fl is not null) label_both, count(*) filter (where ml<>fl) label_diff,
 count(*) filter (where mse is not null and fse is not null) series_both, count(*) filter (where mse<>fse) series_diff
from one;
-- ===== 品番キー以外の題名一致 =====
-- 題名は一致するが品番キーでは組にならない MGS×FANZA
with r as (select id, source, md5(lower(regexp_replace(title,'[[:space:]　【】\[\]（）()]','','g'))) t,
  regexp_match(regexp_replace(case when source='mgs' then maker_code else external_id end,'^(h_[0-9]+)?[0-9_]*',''),'^([A-Za-z]{2,})-?0*([0-9]{1,7})(ai)?$','i') m from videos where source in ('mgs','FANZA')),
n as materialized (select id,source,t, upper(m[1])||'-'||(m[2]::numeric)::text||coalesce(upper(m[3]),'') code from r)
select count(*) title_pairs, count(*) filter (where m.code=f.code) same_code, count(*) filter (where m.code<>f.code) other_code, count(*) filter (where m.code is null or f.code is null) code_unknown, count(distinct m.id) filter (where m.code is distinct from f.code or m.code is null) mgs_rows_without_code_match
from n m join n f on m.t=f.t and f.source='FANZA' where m.source='mgs';

-- ===== 未処理日、上書き対象、ランキングの再照合 =====
select source, release_date, status, finished_at at time zone 'Asia/Tokyo' finished_jst, fetched from ingestion_ops.date_runs order by release_date, source, started_at;
select source, extract(hour from product_released_at at time zone 'UTC') h, count(*) from videos where created_at>=now()-interval '30 days' group by 1,2 order by 1,3 desc;
select source, count(*) rows_in_pending_range, count(*) filter (where sample_video_url is not null) with_sample from videos v
 where source in ('FANZA','FANZA_AMATEUR') and product_released_at>='2026-09-07' and product_released_at<'2026-12-26'
 and not exists (select 1 from ingestion_ops.date_runs d where d.source=v.source and d.status='success' and d.release_date=v.product_released_at::date) group by 1;
select r.source, count(*) total, count(r.video_id) stored_resolved, count(v.id) resolved_now, max(r.updated_at) from fanza_rankings r left join videos v on v.external_id=r.external_id group by 1;
select source, count(*) filter (where sample_video_url is not null) sample, count(*) filter (where series is not null) series, count(*) filter (where label is not null) label, count(*) filter (where price is not null) price from videos group by 1;
select to_regclass('public.video_availability') availability;

-- ===== 供給充足日率（直近 30 発売日、翌日から 48 時間以内） =====
with d as (select generate_series((now() at time zone 'Asia/Tokyo')::date-30, (now() at time zone 'Asia/Tokyo')::date-1, interval '1 day')::date as day),
s as (select unnest(array['FANZA','FANZA_AMATEUR','mgs']) source),
x as (select s.source, d.day, (select min(finished_at at time zone 'Asia/Tokyo') from ingestion_ops.date_runs r where r.source=s.source and r.release_date=d.day and r.status='success') done from s cross join d)
select source, count(*) days, count(*) filter (where done <= day + interval '3 days') within_48h,
 percentile_cont(0.95) within group (order by extract(epoch from coalesce(done, now() at time zone 'Asia/Tokyo') - (day + interval '1 day'))/86400) lag_p95_days
from x group by 1 order by 1;

COMMIT;
