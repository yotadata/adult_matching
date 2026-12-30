-- 1 回の呼び出しを 1 文にして、statement_timeout が呼び出しごとにかかるようにする。
-- 時間切れになった回は ERROR になる
\set ON_ERROR_STOP off
create or replace function pg_temp.measure(q text, off int) returns text language plpgsql as $$
declare t timestamptz := clock_timestamp(); n int;
begin
  n := coalesce(json_array_length(public.explore_videos(p_query => q, p_limit => 30, p_offset => off)), 0);
  return format('%s offset=%s rows=%s %sms', rpad(q, 14), off, n, round(extract(epoch from clock_timestamp() - t) * 1000));
end $$;
set role anon;
set statement_timeout = '3s';
\pset tuples_only on
\pset format unaligned
select format('select pg_temp.measure(%L, %s)', q, off)
from unnest(array['佐藤美咲0','さとうみさき','佐藤','さと','さくら','ゆい','花音','佐藤 旅行','花音 旅行','佐藤 さくら','旅行','人妻 温泉','花音 佐藤 さと','花音 花音 花音 花音 花音 花音','花音 月乃','花音 月乃 佐藤 さと 高橋 田中','佐藤 鈴木 高橋 田中 伊藤 渡辺 山本 中村 小林 加藤','該当なし語'])
  with ordinality as a(q, i), unnest(array[0, 600]) as off
order by i, off
\gexec
-- 関数内の文は 6 回目から汎用の実行計画になり得るので、同じ接続で繰り返す
select 'select pg_temp.measure(''花音'', 0)' from generate_series(1, 8)
\gexec
-- 2 文字以下の 1 語・1 ページ目・20 件以下は別の経路を通る
select '短い語の経路 ' || q || ' ' || coalesce(json_array_length(public.explore_videos(p_query => q, p_limit => 20)), 0) from unnest(array['佐藤']) q;
select '短い語の経路 花音 ' || json_array_length(public.explore_videos(p_query => '花音', p_limit => 20));
