-- 作品を指す番号（配信品番、メーカー品番、販売店の品番など）を、種類と出どころを分けて持つ。
-- 取得元に書かれた値だけを入れる。変換や突き合わせで作った値は入れない。
-- 投入は scripts/load_video_identifiers で行う。

create table public.video_identifiers (
  id          bigint generated always as identity primary key,
  video_id    uuid not null references public.videos (id) on delete cascade,
  id_type     text not null check (id_type in ('delivery', 'maker', 'retailer', 'mail_order', 'jan')),
  value       text not null check (value <> ''),
  -- 検索と照合にだけ使う。表示や作品の統合の根拠にはしない
  search_key  text generated always as (upper(replace(value, '-', ''))) stored,
  edition     text,  -- DVD、Blu-ray など、取得元の表記のまま。不明は null
  source      text not null check (source in ('fanza_api', 'fanza_page', 'maker_official', 'mgs')),
  source_url  text,
  checked_at  timestamptz,  -- 取得元を見た日時。不明は null
  created_at  timestamptz not null default now(),
  unique nulls not distinct (video_id, id_type, source, edition, value)
);
create index video_identifiers_search_key_idx on public.video_identifiers (search_key);

-- 画面で使うと決めるまで、公開ロールには読ませない
alter table public.video_identifiers enable row level security;
revoke all on public.video_identifiers from anon, authenticated;
grant select, insert, update, delete on public.video_identifiers to service_role;
