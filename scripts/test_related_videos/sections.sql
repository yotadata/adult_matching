-- メーカーと女優×ジャンルの区分を確認する架空データ。表と関数は本番の形を必要な列だけ写したもの
create table tag_video_totals (tag_id uuid primary key references tags, video_count bigint not null);
create table tag_video_order (tag_id uuid references tags, video_id uuid references videos, released_at timestamptz);
create table catalog_entities (id uuid primary key, kind text not null, name text not null, status text not null);
create table catalog_video_order (entity_id uuid references catalog_entities, video_id uuid references videos, released_at timestamptz);
create table performer_tag_index (performer_id uuid references performers, tag_id uuid references tags, video_count bigint);

select add_video(n, 'メーカーの作品 ' || n, null, array['other'], array[]::text[]) from generate_series(50, 52) n;
-- 総集編は「同じ出演者の作品」に入らないので、女優×ジャンルの区分に残る
select add_video(53, 'ジャンルを絞った作品', null, array['t5','ベスト・総集編'], array['P1']);
select add_video(54, 'メーカーのVR作品', null, array['VR専用'], array[]::text[]);
update videos set delisted_at = now() where id = vid(52);

insert into tag_video_totals select tag_id, count(*) from video_tags group by tag_id;
insert into catalog_entities values ('00000000-0000-4000-9000-000000000001', 'maker', 'メーカーM', 'published');
insert into catalog_video_order select '00000000-0000-4000-9000-000000000001', vid(n), now()
  from unnest(array[1, 50, 51, 52, 54]) n;
insert into performer_tag_index select p.id, t.id, 5 from performers p, tags t where p.name = 'P1' and t.name = 't5';

create function get_performer_tag_page(p_performer_id uuid, p_tag_id uuid, p_offset int, p_limit int)
returns jsonb language sql stable as $$
  select jsonb_build_object('video_ids', coalesce(jsonb_agg(vp.video_id order by vp.video_id desc), '[]'))
  from video_performers vp join video_tags vt on vt.video_id = vp.video_id and vt.tag_id = p_tag_id
  where vp.performer_id = p_performer_id
$$;

-- 出演者が複数で、女優×ジャンルもメーカーもない作品（ジャンルの区分を確認する）
select add_video(60, '共演の基準', null, array['g','g2'], array['Q1','Q2']);
select add_video(61, 'Q1の別の作品', null, array['other'], array['Q1']);
select add_video(100 + i, 'ジャンルgの作品 ' || i, null, array['g'], array[]::text[]) from generate_series(1, 12) i;

-- 題名が基準の作品と同じ（全角半角の違いだけ）ものは、追加の区分にも出さない
select add_video(55, '基準の作品 Part Ａ', null, array['other'], array[]::text[]);
insert into catalog_video_order values ('00000000-0000-4000-9000-000000000001', vid(55), now());

select add_video(200 + i, 'ジャンルt5の作品 ' || i, null, array['t5'], array[]::text[]) from generate_series(1, 12) i;

truncate tag_video_totals;
insert into tag_video_totals select tag_id, count(*) from video_tags group by tag_id;
insert into tag_video_order select vt.tag_id, v.id, v.product_released_at from video_tags vt join videos v on v.id = vt.video_id;

create table performer_video_order (performer_id uuid references performers, video_id uuid references videos, released_at timestamptz);
insert into performer_video_order select vp.performer_id, v.id, v.product_released_at
  from video_performers vp join videos v on v.id = vp.video_id where v.delisted_at is null;
create table catalog_stats (entity_id uuid primary key references catalog_entities, video_count bigint not null);
insert into catalog_stats values ('00000000-0000-4000-9000-000000000001', 1234);
update videos set duration_seconds = 7200 where id = vid(1);

-- 同じ日の作品がある並びでは「何本目」を出さないことの確認用
insert into performer_video_order select p.id, vid(61), v.product_released_at
  from performers p, videos v where p.name = 'Q2' and v.id = vid(60);

grant select on all tables in schema public to anon;
