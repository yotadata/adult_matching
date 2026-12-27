-- 表示回数の入力が、それぞれ何件の作品に対応するか。2 件以上があれば選定は止まる。読み取りだけ
with i as (
  select split_part(x, ':', 1) input, split_part(x, ':', 2)::bigint impressions from unnest(string_to_array(:'imp', ' ')) x where x <> ''
)
select i.input, i.impressions, count(v.id) matched, min(v.id::text) video_id
from i left join videos v on v.id between (rpad(i.input, 32, '0'))::uuid and (rpad(i.input, 32, 'f'))::uuid
group by i.input, i.impressions order by i.input collate "C", i.impressions;
