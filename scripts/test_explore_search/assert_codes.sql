-- 品番の検索と、作品詳細に出す品番。作品はここで足して、最後に戻す
begin;
insert into videos (id, external_id, source, title, maker_code, duration_seconds)
select ('00000000-0000-4000-8000-0000000000' || n)::uuid, e, s, '架空の作品' || n, m, d
from (values
  ('c1', 'ssis00144',         'FANZA',         null,           7200),
  ('c2', '1akdl00374',        'FANZA',         null,           10500),
  ('c3', 'mgs_110AKDL-374',   'mgs',           '110AKDL-374',  10440),
  ('c4', 'fjin00093',         'FANZA',         null,           7200),
  ('c5', 'fjin00093b',        'FANZA',         null,           3600),
  ('c6', 'h_1651kist0700001', 'FANZA',         null,           7200),
  ('c7', 'h_1489j99138a',     'FANZA',         null,           7200),
  ('c8', 'h_1724a001g00001',  'FANZA',         null,           7200),
  ('c9', '149rd01213',        'FANZA',         null,           7200),
  ('d1', 'mywife710',         'FANZA_AMATEUR', null,           3600),
  ('d2', 'mgs_300MIUM-001',   'mgs',           '300MIUM-001',  3600),
  ('d3', 'aiddb00046',        'FANZA',         null,           7200),
  ('d4', '1akdl00345b',       'FANZA',         null,           3600),
  ('d5', 'h_1489j99200',      'FANZA',         null,           7200),
  ('d6', '1wxyz00055',        'FANZA',         null,           9000),
  ('d7', 'mgs_110WXYZ-055',   'mgs',           '110WXYZ-055',  7200)
) as v(n, e, s, m, d);
insert into video_identifiers (video_id, id_type, value, edition, source)
values ('00000000-0000-4000-8000-0000000000c9', 'maker', 'TMRD1213', 'DVD', 'maker_official');

create function pg_temp.found(q text) returns text language sql as $$
  select coalesce(string_agg(right(e->>'id', 2), ',' order by right(e->>'id', 2)), '')
  from json_array_elements(public.explore_videos(p_query => q)) e
$$;
set local role anon;
do $$
declare c record; got text;
begin
  for c in select * from (values
    ('SSIS-144', 'c1'), ('ssis144', 'c1'), ('ＳＳＩＳ－１４４', 'c1'), ('ssis00144', 'c1'), ('SSIS-14', ''),
    ('AKDL-374', 'c2,c3'), ('110AKDL-374', 'c2,c3'), ('1akdl00374', 'c2,c3'),
    ('FJIN-093', 'c4,c5'), ('FJIN-093b', 'c5'), ('FJIN-093a', ''),
    ('kist07-1', 'c6'), ('J99-138a', 'c7'), ('A001-G01', 'c8'),
    ('TMRD-1213', 'c9'), ('RD-1213', 'c9'), ('mywife-710', 'd1'),
    ('MIUM-001', 'd2'), ('300MIUM-001', 'd2'),
    ('SSIS-144 架空', 'c1'), ('SSIS-144 該当なし', '')
  ) as t(q, expected)
  loop
    got := pg_temp.found(c.q);
    if got is distinct from c.expected then
      raise exception 'NG search % expected=% got=%', c.q, c.expected, got;
    end if;
  end loop;

  for c in select * from (values
    ('c1', 'SSIS-144'), ('c2', 'AKDL-374'), ('c3', 'AKDL-374'), ('c4', 'FJIN-093'), ('c5', null),
    ('c6', null), ('c7', null), ('c8', 'A001-G01'), ('c9', 'TMRD-1213'),
    ('d1', null), ('d2', null), ('d3', null), ('d4', 'AKDL-345b'),
    -- 接頭辞があって末尾の英字がない j99 も出さない。再生時間が違う組の MGS は短い形にしない
    ('d5', null), ('d7', null)
  ) as t(n, expected)
  loop
    got := public.video_display_code(('00000000-0000-4000-8000-0000000000' || c.n)::uuid);
    if got is distinct from c.expected then
      raise exception 'NG display % expected=% got=%', c.n, c.expected, got;
    end if;
  end loop;
end $$;
rollback;
