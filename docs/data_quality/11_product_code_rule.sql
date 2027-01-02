-- 「配信品番の接頭辞を除くと、英字と番号がメーカー品番になる」法則が、ID のどの形で通用するかを測る
-- 本番の表は読むだけ。作るのは接続を閉じると消える一時テーブルだけ
\pset footer off
set statement_timeout = '110s';

create temp table f as
  select v.id, v.source, v.external_id as ext, v.duration_seconds as sec,
         upper(normalize(v.title, NFKC)) as title,
         lower(regexp_replace(normalize(v.title, NFKC), '[[:space:][:punct:]【】「」『』（）・、。～〜♪♡☆★…！？]', '', 'g')) as k,
         regexp_match(lower(v.external_id), '^(h_[0-9]+|[0-9]+)?([a-z]+)([0-9]+)([a-z]{0,3})$') as p,
         not exists (select 1 from public.video_tags vt join public.tags t on t.id = vt.tag_id
                     where vt.video_id = v.id and t.name in ('VR', 'VR対応', 'VR専用', 'ハイクオリティVR', '8KVR')) as not_vr
  from public.videos v
  where v.source in ('FANZA', 'FANZA_AMATEUR') and v.delisted_at is null;

-- 形 = 接頭辞の種類 / 数字部の桁数と先頭の 0 / 末尾の英字
create temp table s as
  select id, source, sec, title, k, ext, not_vr, p[2] as letters, p[3]::numeric as num,
         case when p is null then '解釈できない'
              else case when p[1] is null then 'なし' when p[1] like 'h\_%' then 'h_' else '数字' end
                   || ' / ' || length(p[3]) || '桁'
                   || case when p[3] like '00%' then '（先頭00）' when p[3] like '0%' then '（先頭0）' else '' end
                   || case when p[4] <> '' then ' + 末尾英字' else '' end
         end as shape
  from f;
create index on s (k);
analyze s;

create temp table m as
  select upper(maker_code) as code, duration_seconds as sec,
         lower(regexp_replace(normalize(title, NFKC), '[[:space:][:punct:]【】「」『』（）・、。～〜♪♡☆★…！？]', '', 'g')) as k,
         regexp_match(upper(maker_code), '^[0-9]*([A-Z]+)-0*([0-9]+)[A-Z]{0,3}$') as p
  from public.videos where source = 'mgs' and delisted_at is null and duration_seconds > 0;
analyze m;

-- MGS の同じ作品（題名と再生時間で判定。番号は条件にしない）との比較
create temp table mgs_check as
  select s.id, bool_or(upper(s.letters) = m.p[1] and s.num = m.p[2]::numeric) as ok,
         min(m.code) as mgs_code
  from m join s on s.k = m.k and abs(s.sec - m.sec) <= 180
  where m.p is not null and length(m.k) >= 10 group by s.id;

-- 題名に書かれた品番との比較（その作品自身の番号とは限らない）
create temp table title_check as
  select s.id, bool_or(upper(s.letters) = x[1] and s.num = x[2]::numeric) as ok
  from s cross join lateral regexp_matches(s.title, '(?<![A-Z])([A-Z]{2,6})-([0-9]{3,5})(?![0-9])', 'g') x
  group by s.id;

set default_transaction_read_only = on;
begin;

\echo '# 1. 形ごと（サイトに出る FANZA 系の作品数と、答え合わせ）'
select s.shape, count(*) as works, count(*) filter (where source = 'FANZA_AMATEUR') as amateur,
       count(g.id) as mgs_pairs, count(*) filter (where g.ok) as mgs_ok,
       count(t.id) as title_codes, count(*) filter (where t.ok) as title_ok
from s left join mgs_check g on g.id = s.id left join title_check t on t.id = s.id
where not_vr group by 1 order by works desc;

\echo '# 2. MGS と合わない組が多い英字部'
select s.letters, count(*) as pairs, count(*) filter (where g.ok is not true) as ng,
       min(s.ext) filter (where g.ok is not true) as fanza_example,
       min(g.mgs_code) filter (where g.ok is not true) as mgs_example
from s join mgs_check g on g.id = s.id where not_vr and s.letters is not null
group by 1 having count(*) filter (where g.ok is not true) >= 5 order by ng desc limit 20;

\echo '# 3. MGS との比較の合計（英字部が ai・re で始まるものを分ける）'
select case when s.shape = '解釈できない' then '解釈できない'
            when s.letters ~ '^(ai|re)' then 'ai・re で始まる' else 'そのほか' end as kind,
       count(*) as pairs, count(*) filter (where g.ok) as ok
from s join mgs_check g on g.id = s.id where not_vr group by 1 order by 1;

\echo '# 4. 解釈できない ID の形（数字を 9、英字を a に置き換え）'
select regexp_replace(regexp_replace(lower(ext), '[a-z]', 'a', 'g'), '[0-9]', '9', 'g') as pattern,
       count(*) as works, min(ext) as example
from s where not_vr and shape = '解釈できない' group by 1 order by 2 desc limit 10;

\echo '# 5. 題名の品番と合わない例（英字部ごと）'
select s.letters, count(*) as ng, min(s.ext) as fanza_example,
       min((select string_agg(x[1] || '-' || x[2], ' ') from regexp_matches(s.title, '(?<![A-Z])([A-Z]{2,6})-([0-9]{3,5})(?![0-9])', 'g') x)) as title_code
from s join title_check t on t.id = s.id where s.not_vr and not t.ok and s.letters is not null
group by 1 order by ng desc limit 15;

\echo '# 6. h_1724 の形（a001g00001 → A001-G01）を MGS の同じ作品と比べる'
with h as (
  select id, sec, k, regexp_match(lower(ext), '^h_1724([a-z][0-9]{3})([a-z])0*([0-9]+)$') as p from s where not_vr),
mg as (select upper(maker_code) as code, duration_seconds as sec,
         lower(regexp_replace(normalize(title, NFKC), '[[:space:][:punct:]【】「」『』（）・、。～〜♪♡☆★…！？]', '', 'g')) as k
       from public.videos where source = 'mgs' and delisted_at is null),
j as (
  select h.id, bool_or(regexp_replace(mg.code, '^[0-9]*', '') = upper(h.p[1] || '-' || h.p[2] || lpad(h.p[3], 2, '0'))) as ok
  from h join mg on mg.k = h.k and abs(h.sec - mg.sec) <= 180
  where h.p is not null and length(h.k) >= 10 group by h.id)
select (select count(*) from h where p is not null) as works, count(*) as mgs_pairs, count(*) filter (where ok) as ok from j;

rollback;
