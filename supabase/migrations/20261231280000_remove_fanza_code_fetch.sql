-- FANZA の作品ページの毎日の取得はやめたので、そのためのものを消す。
-- video_identifier_checks は一度も書き込んでいない（2026-12-29 に本番で 0 行を確認）。

drop function public.fanza_code_fetch_targets(int);
drop function public.add_delivery_identifiers();
drop table public.video_identifier_checks;
drop index public.videos_fanza_code_targets_idx;
drop index public.videos_created_at_idx;
