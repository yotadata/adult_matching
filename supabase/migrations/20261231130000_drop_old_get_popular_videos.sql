-- get_popular_videos が引数の順番違いで2つ残り、名前付き引数の呼び出しが
-- PGRST203（どちらを呼ぶか決められない）で失敗していた。
-- 古い方を削除し、20260611200000 で作った (limit_count, lookback_days, user_uuid) を残す
drop function if exists public.get_popular_videos(uuid, integer, integer);
