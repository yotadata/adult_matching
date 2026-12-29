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

grant select on all tables in schema public to anon;
