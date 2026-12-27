-- 本番と同じ規模（作品 23.8 万、最大タグ 15.5 万、女優の最大 1,600）で、移行時間と読むブロック数を測る
insert into videos (id, title, product_released_at)
  select vid(n), repeat('x', 1200), timestamptz '2000-01-01' + (random() * 9000) * interval '1 day' from generate_series(1000, 238000) n;
insert into tags select ('30000000-0000-4000-8000-' || lpad(n::text, 12, '0'))::uuid, 'scale' || n from generate_series(1, 20) n;
insert into video_tags select vid(n), '30000000-0000-4000-8000-000000000001' from generate_series(1000, 156000) n;
insert into video_tags select vid(n), ('30000000-0000-4000-8000-' || lpad((2 + (n + k) % 19)::text, 12, '0'))::uuid
  from generate_series(1000, 238000) n, generate_series(1, 6) k;
insert into video_performers select vid(n), '20000000-0000-4000-8000-000000000001' from generate_series(1000, 2600) n;
analyze;
