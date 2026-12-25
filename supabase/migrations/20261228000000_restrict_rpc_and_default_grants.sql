-- 1. update_user_features は本人確認がなく、任意のユーザーの集計を誰でも再計算できた。
--    呼び出し元は embed-user（service_role。本人のトークンを確認してから呼ぶ）だけ
revoke execute on function public.update_user_features(uuid) from public, anon, authenticated;
grant execute on function public.update_user_features(uuid) to service_role;

-- 2. 新しいテーブルに anon / authenticated の書き込み権限が既定で付かないようにする。
--    クライアントから書き込むテーブルは、今後マイグレーションで明示的に grant する
alter default privileges for role postgres in schema public
  revoke insert, update, delete, truncate on tables from anon, authenticated;
