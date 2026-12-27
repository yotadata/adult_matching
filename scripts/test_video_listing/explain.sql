select pg_size_pretty(pg_total_relation_size('tag_video_order')) as tag_order, pg_size_pretty(pg_total_relation_size('performer_video_order')) as performer_order;
set role anon;
\echo == 最大タグ 1 ページ目
explain (analyze, buffers, costs off) select video_id from tag_video_order where tag_id = '30000000-0000-4000-8000-000000000001' order by released_at desc, video_id desc limit 24;
\echo == 最大タグ 最終ページ
explain (analyze, buffers, costs off) select video_id from tag_video_order where tag_id = '30000000-0000-4000-8000-000000000001' order by released_at desc, video_id desc offset 154992 limit 24;
\echo == 女優の件数
explain (analyze, buffers, costs off) select count(*) from performer_video_order where performer_id = '20000000-0000-4000-8000-000000000001';
