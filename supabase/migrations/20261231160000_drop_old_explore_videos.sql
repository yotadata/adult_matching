-- maker・series を足す前の explore_videos が残っていて、引数を省いた呼び出しがどちらか決められず失敗する。
-- アプリは7引数の方を呼んでいる
drop function if exists public.explore_videos(text, uuid, uuid, integer, integer);
