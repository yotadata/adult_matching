-- ゲストの人気作品が取得できることを確認する（読み取りのみ）。
-- videos-feed / videos-grid は失敗しても空いた枠をランダムで埋めるので、画面からは気づけない。
-- アプリと同じロール・引数名・時間の上限で呼び、エラーか0件なら失敗させる
begin read only;
set local role anon;
set local statement_timeout = '3s';
do $$
begin
  if not exists (
    select 1 from public.get_popular_videos(user_uuid => null, limit_count => 30, lookback_days => 7)
  ) then
    raise exception '人気作品が0件です';
  end if;
end $$;
rollback;
