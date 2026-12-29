-- 推定で作った品番をやめる。画面は video_identifiers のメーカー品番を読む。
-- video_product_codes の official の 17,575 行は、video_identifiers の DVD の値と一致する（2026-12-29 に本番で確認）。

grant select on public.video_identifiers to anon, authenticated;
-- 画面に出すのはメーカー品番だけ。配信品番と販売店の品番は読ませない
create policy video_identifiers_read_maker on public.video_identifiers
  for select to anon, authenticated using (id_type = 'maker');

drop table public.video_product_codes;
