-- 画面の紹介の文を確認する追加の架空データ。DB の確認（assert.sql）の後に当てる
alter table videos add column maker text, add column series text, add column duration_seconds int;

-- 紹介の文の確認: 作品が 2 本の女優と、ジャンルの出演作が多い女優
insert into performers values ('20000000-0000-4000-8000-000000000004', '少数の女優');
insert into video_performers select vid(n), '20000000-0000-4000-8000-000000000004' from generate_series(99, 100) n;
update videos set maker = 'テストメーカー', duration_seconds = 3600 where id = vid(100);
create table performer_tag_index (performer_id uuid references performers, tag_id uuid references tags, video_count bigint);
insert into performer_tag_index values ('20000000-0000-4000-8000-000000000001', '10000000-0000-4000-8000-000000000001', 30);
grant select on performer_tag_index to anon;
