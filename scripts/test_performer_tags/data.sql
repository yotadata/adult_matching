-- テスト女優は作品 1〜30。VR が 1 本（30 番）あるので、対象は 29 本
update performers set fanza_actress_id = '1' where id = '20000000-0000-4000-8000-000000000001';
insert into performers (id, name, fanza_actress_id) values
  ('20000000-0000-4000-8000-000000000004', '共演者', '4'), ('20000000-0000-4000-8000-000000000005', '別の女優', '5');
insert into tags values
  ('10000000-0000-4000-8000-000000000010', 'VR'), ('10000000-0000-4000-8000-000000000011', 'ハイビジョン'),
  ('10000000-0000-4000-8000-000000000012', 'ほぼ全部'), ('10000000-0000-4000-8000-000000000013', '四本'),
  ('10000000-0000-4000-8000-000000000014', '五本'), ('10000000-0000-4000-8000-000000000015', '一本');
insert into video_tags values (vid(2), '10000000-0000-4000-8000-000000000015');
insert into video_tags values (vid(30), '10000000-0000-4000-8000-000000000010'), (vid(30), '10000000-0000-4000-8000-000000000014');
insert into video_tags select vid(n), '10000000-0000-4000-8000-000000000011' from generate_series(1, 10) n;
insert into video_tags select vid(n), '10000000-0000-4000-8000-000000000012' from generate_series(1, 25) n;
insert into video_tags select vid(n), '10000000-0000-4000-8000-000000000013' from generate_series(1, 4) n;
insert into video_tags select vid(n), '10000000-0000-4000-8000-000000000014' from generate_series(1, 5) n;
-- 別の女優は作品 41〜60 のうち 6 本が「五本」
insert into video_performers select vid(n), '20000000-0000-4000-8000-000000000005' from generate_series(41, 60) n;
insert into video_tags select vid(n), '10000000-0000-4000-8000-000000000014' from generate_series(41, 46) n;
insert into video_performers select vid(n), '20000000-0000-4000-8000-000000000004' from generate_series(1, 3) n;
insert into catalog_entities (id, kind, key, maker_key, name, status) values
  ('aaaaaaaa-0000-4000-8000-000000000002', 'series', 's', 'm', 'テストシリーズ', 'published');
insert into catalog_video_order (entity_id, video_id, released_at)
  select 'aaaaaaaa-0000-4000-8000-000000000002', vid(n), now() from generate_series(1, 2) n;
