-- 本番に近い規模（作品 24 万、女優 2 万、出演 33 万、1 人の最大 1,600）。名前と読みは架空
select setseed(0.5);
create temp table parts as
select n, (array['佐藤','鈴木','高橋','田中','伊藤','渡辺','山本','中村','小林','加藤','吉田','山田','松本','井上','木村','清水','森','橋本','石川','前田'])[n] as s,
  (array['さとう','すずき','たかはし','たなか','いとう','わたなべ','やまもと','なかむら','こばやし','かとう','よしだ','やまだ','まつもと','いのうえ','きむら','しみず','もり','はしもと','いしかわ','まえだ'])[n] as sk,
  (array['美咲','結衣','陽菜','葵','さくら','愛','優奈','莉子','美月','七海','彩花','凛','真央','楓','杏','詩織','麻衣','千尋','舞','遥'])[n] as g,
  (array['みさき','ゆい','ひな','あおい','さくら','あい','ゆうな','りこ','みづき','ななみ','あやか','りん','まお','かえで','あん','しおり','まい','ちひろ','まい','はるか'])[n] as gk
from generate_series(1, 20) n;
insert into performers (id, name, ruby, fanza_actress_id)
select md5('p' || i)::uuid, a.s || b.g || (i / 400), a.sk || b.gk, 'scale' || i
from generate_series(0, 19999) i
join parts a on a.n = i % 20 + 1 join parts b on b.n = (i / 20) % 20 + 1;

create temp table words as select array['人妻','中出し','美少女','巨乳','温泉','旅行','先輩','彼女','誘惑','密着','撮影','初めて','最高','秘密','放課後','出張','相部屋','内緒','限界','一泊二日','完全版','総集編','独占','新人','清楚','大胆','帰り道','二人きり','週末','真夏'] w;
-- 本番の行は幅が広い（説明文と画像 URL の配列がある）ので、同じように太らせる
insert into videos (id, external_id, source, title, maker, series, distribution_code, product_released_at, sample_video_url, thumbnail_url, description, image_urls)
select md5('v' || n)::uuid, 'scale' || n, 'FANZA',
  (select string_agg(w[1 + floor(random() * 30)::int], 'の' ) from words, generate_series(1, 12) g where n > 0),
  case when n % 6 = 0 then 'メーカー大' else 'メーカー' || (n % 800) end, 'シリーズ' || (n % 5000), lpad(n::text, 13, '4'),
  timestamptz '2000-01-01' + random() * 9000 * interval '1 day', 'https://example.invalid/s.mp4', 'https://example.invalid/t.jpg',
  repeat(md5('d' || n), 8), array(select 'https://example.invalid/images/' || md5(n::text || g) || '.jpg' from generate_series(1, 12) g)
from generate_series(1, 240000) n;
insert into video_performers (video_id, performer_id)
select md5('v' || n)::uuid, md5('p' || floor(power(random(), 2) * 20000)::int)::uuid from generate_series(1, 240000) n
union select md5('v' || n)::uuid, md5('p' || floor(random() * 20000)::int)::uuid from generate_series(1, 90000) n
union select md5('v' || n)::uuid, md5('p7')::uuid from generate_series(1, 1600) n
on conflict do nothing;
insert into fanza_rankings (video_id, rank, source, external_id)
select md5('v' || n * 7)::uuid, n, 'scale', 'scale' || n from generate_series(1, 1000) n;
insert into tags (id, name) values (md5('t1')::uuid, 'scale多い'), (md5('t2')::uuid, 'scale少ない'), (md5('t3')::uuid, 'scale空');
insert into video_tags (video_id, tag_id)
select md5('v' || n)::uuid, md5('t1')::uuid from generate_series(1, 240000, 3) n
union all select md5('v' || n)::uuid, md5('t2')::uuid from generate_series(1, 240000, 2000) n;
refresh materialized view listed_performers;
vacuum analyze;
-- 最悪に近い語: 女優の 4 人に 1 人（出演の 3 割前後）が当たる
update performers set name = name || '花音' where ('x' || substr(id::text, 1, 4))::bit(16)::int % 4 = 0;
update performers set name = name || '月乃' where ('x' || substr(id::text, 1, 4))::bit(16)::int % 4 = 1;
refresh materialized view listed_performers;
vacuum analyze;
