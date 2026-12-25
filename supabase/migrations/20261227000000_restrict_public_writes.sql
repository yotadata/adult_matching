-- 公開されている anon キーで書き込めたテーブルを閉じる。
-- 正当な書き込みは、取り込み（service_role: RLS を通らない）、
-- toggle_list_like（SECURITY DEFINER）、ログインユーザー本人の判定だけ。

-- 1. 作品カタログ: 誰でも追加できたポリシーを削除する
drop policy if exists "insert videos" on public.videos;
drop policy if exists "insert video_tags" on public.video_tags;
drop policy if exists "insert video_performers" on public.video_performers;

-- 後からポリシーが足されても書けないように、権限自体も外す
revoke insert, update, delete, truncate on
  public.videos,
  public.video_tags,
  public.video_performers,
  public.video_embeddings,
  public.tags,
  public.tag_groups,
  public.performers,
  public.fanza_rankings
from anon, authenticated;

-- 2. 公開リストのいいね: 誰でも全件削除・任意の追加ができた。
--    画面は toggle_list_like だけを使うので、直接の書き込みは不要
drop policy if exists "list_likes_public_insert" on public.list_likes;
drop policy if exists "list_likes_owner_delete" on public.list_likes;
revoke insert, update, delete, truncate on public.list_likes from anon, authenticated;

-- 3. 判定履歴: 他人の user_id を指定して追加できた。本人の行だけにする。
--    ゲストの判定は端末に保存し、ログイン後に本人として送るため anon は不要
drop policy if exists "insert own decisions" on public.user_video_decisions;
create policy "insert own decisions" on public.user_video_decisions
  for insert to authenticated
  with check ((select auth.uid()) = user_id);
revoke insert, update, delete, truncate on public.user_video_decisions from anon;
