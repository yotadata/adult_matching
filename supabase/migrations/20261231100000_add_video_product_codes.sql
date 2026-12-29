-- DVD 通販の一覧で作品ごとに確認できた品番の保存先。根拠（元の値、規則、照合先）を一緒に残す。
-- 調査: docs/seo/product_code/verification.md

create table public.video_product_codes (
  video_id uuid primary key references public.videos (id) on delete cascade,
  code text not null check (code ~ '^[A-Z]+-[0-9]{3,}$'),
  source_external_id text not null,  -- 変換元の配信 ID
  rule text not null,                -- 変換規則
  rules_version text not null,
  dvd_content_id text not null,      -- 照合できた DVD 通販の商品 ID
  verified_at timestamptz not null default now()
);

-- 表示に使うので誰でも読める。書き込みは service_role だけ
alter table public.video_product_codes enable row level security;
create policy video_product_codes_read on public.video_product_codes
  for select to anon, authenticated using (true);
revoke all on public.video_product_codes from anon, authenticated;
grant select on public.video_product_codes to anon, authenticated;
grant select, insert, update, delete on public.video_product_codes to service_role;
