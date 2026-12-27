-- DVD 通販の商品 ID と照合しただけの値（候補）と、公式情報で確認した品番を記録で分ける。
-- 今ある行はすべて candidate になる。画面にはどちらも出すので、読める範囲は変えない
alter table public.video_product_codes
  add column kind text not null default 'candidate' check (kind in ('candidate', 'official')),
  add column official_source_url text,
  add column official_confirmed_at timestamptz,
  add constraint video_product_codes_official_evidence
    check (kind = 'candidate' or (official_source_url is not null and official_confirmed_at is not null));
