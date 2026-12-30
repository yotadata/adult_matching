insert into performers (id, name, ruby, fanza_actress_id) values
  ('00000000-0000-4000-8000-0000000000a1', '架空花子', 'かくうはなこ', '1'),
  ('00000000-0000-4000-8000-0000000000a2', '見本さくら（旧見本もも）', 'みほんさくらみほんもも', '2'),
  ('00000000-0000-4000-8000-0000000000a3', '非表示太郎', 'ひひょうじたろう', null);
insert into videos (id, external_id, source, title, product_released_at)
select ('00000000-0000-4000-8000-0000000000b' || n)::uuid, 'es-' || n, 'FANZA', t, timestamptz '2026-01-01' + n * interval '1 day'
from (values (1, '夏の旅行'), (2, '冬の旅行'), (3, '共演作'), (4, '出演者のいない旅行'), (5, '取り下げた旅行'), (6, '架空花子の総集編')) as v(n, t);
update videos set delisted_at = now() where external_id = 'es-5';
insert into video_performers (video_id, performer_id)
select ('00000000-0000-4000-8000-0000000000b' || v)::uuid, ('00000000-0000-4000-8000-0000000000' || p)::uuid
from (values (1, 'a1'), (2, 'a2'), (3, 'a1'), (3, 'a2'), (4, 'a3'), (5, 'a1')) as x(v, p);
refresh materialized view listed_performers;
