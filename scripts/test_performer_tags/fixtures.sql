-- scripts/test_video_listing/fixtures.sql の後に当てる追加の架空データ。先に列を足す
alter table videos add column if not exists maker text, add column if not exists series text,
  add column if not exists delisted_at timestamptz, add column if not exists product_url text, add column if not exists sample_video_url text;
alter table performers add column if not exists fanza_actress_id text;
