-- /explore のキーワード検索が時間切れ（3 秒）になるのを直す。
-- 1〜2 文字の語はトライグラム索引が使えず、幅の広い videos を全件読んで 4 列を ILIKE するため、
-- 当たりの少ない語は本番で 3 秒を超えていた。検索に使う文字列だけを小文字 1 列にした表を引く。
-- 載せるのは検索に出せる作品（external_id があり、配信終了でない）だけ
set statement_timeout = 0;

create table public.video_search_texts (
  video_id uuid primary key references public.videos(id) on delete cascade,
  released_at timestamptz,
  body text not null -- 題名・メーカー・シリーズ・配信コードを制御文字 chr(1) でつなぎ、小文字にしたもの
);
alter table public.video_search_texts enable row level security;
revoke all on public.video_search_texts from anon, authenticated;

create function public.sync_video_search_text() returns trigger
language plpgsql security definer set search_path = '' as $$
begin
  if new.external_id is null or new.delisted_at is not null then
    delete from public.video_search_texts where video_id = new.id;
  else
    insert into public.video_search_texts as s (video_id, released_at, body)
    values (new.id, new.product_released_at,
      lower(concat_ws(chr(1), new.title, new.maker, new.series, new.distribution_code)))
    on conflict (video_id) do update set released_at = excluded.released_at, body = excluded.body
    where (s.released_at, s.body) is distinct from (excluded.released_at, excluded.body);
  end if;
  return null;
end $$;

create trigger videos_sync_search_text
after insert or update of title, maker, series, distribution_code, product_released_at, external_id, delisted_at
on public.videos for each row execute function public.sync_video_search_text();

insert into public.video_search_texts (video_id, released_at, body)
select id, product_released_at, lower(concat_ws(chr(1), title, maker, series, distribution_code))
from public.videos where external_id is not null and delisted_at is null;
analyze public.video_search_texts;

-- 本番の定義はリポジトリと違う可能性があるため、関数を書き直さず現在の定義を置き換える。
-- 置き換える箇所が無ければ適用を失敗させる
do $migration$
declare
  fn record;
  definition text;
  changed text;
  hits integer := 0;
  keyword_branch constant text := $new$IF v_keyword <> '' THEN
    -- 検索用の表で語を絞って並べ替え、videos は返す行だけを読む。
    -- 他の条件は結合の形で書き、どちらから引くかは実行計画に任せる
    IF p_tag_id IS NOT NULL THEN
      v_keyword := v_keyword || ' AND EXISTS (SELECT 1 FROM public.video_tags vt WHERE vt.video_id=s.video_id AND vt.tag_id=$1)';
    END IF;
    IF p_performer_id IS NOT NULL THEN
      v_keyword := v_keyword || ' AND EXISTS (SELECT 1 FROM public.video_performers vp WHERE vp.video_id=s.video_id AND vp.performer_id=$2)';
    END IF;
    IF p_maker IS NOT NULL THEN v_keyword := v_keyword || ' AND vi.maker=$6'; END IF;
    IF p_series IS NOT NULL THEN v_keyword := v_keyword || ' AND vi.series=$7'; END IF;
    IF auth.uid() IS NOT NULL THEN
      v_keyword := v_keyword || ' AND NOT EXISTS (
        SELECT 1 FROM public.user_excluded_tags uet
        JOIN public.video_tags vt ON vt.tag_id=uet.tag_id
        WHERE vt.video_id=s.video_id AND uet.user_id=auth.uid())';
    END IF;
    v_sql := format($query$
      WITH ranked_ids AS MATERIALIZED (
        SELECT video_id, min(rank) AS rank FROM public.fanza_rankings
        WHERE video_id IS NOT NULL GROUP BY video_id HAVING min(rank) IS NOT NULL
      ), picked AS MATERIALIZED (
        SELECT s.video_id AS id, r.rank, s.released_at AS product_released_at
        FROM public.video_search_texts s
        LEFT JOIN ranked_ids r ON r.video_id=s.video_id %2$s
        WHERE true %1$s
        ORDER BY r.rank ASC NULLS LAST, s.released_at DESC NULLS LAST
        LIMIT $4 OFFSET $5
      )
      SELECT json_agg(row_to_json(v)) FROM (
        SELECT vi.id, vi.title, vi.external_id, vi.thumbnail_url, vi.thumbnail_vertical_url,
          vi.product_url, vi.distribution_code, vi.product_released_at, vi.source,
          vi.image_urls, vi.sample_video_url
        FROM picked s JOIN public.videos vi ON vi.id=s.id
        ORDER BY s.rank ASC NULLS LAST,s.product_released_at DESC NULLS LAST
      ) v
    $query$, v_keyword,
      CASE WHEN p_maker IS NULL AND p_series IS NULL THEN ''
      ELSE 'JOIN public.videos vi ON vi.id=s.video_id' END);
  ELSIF v_ranked THEN$new$;
begin
  for fn in
    select p.oid from pg_proc p where p.pronamespace = 'public'::regnamespace and p.proname = 'explore_videos'
  loop
    definition := pg_get_functiondef(fn.oid);

    changed := replace(definition, 'v_sql text;', E'v_sql text;\n  v_keyword text := '''';');
    if changed = definition then raise exception 'explore_videos の変数宣言が見つかりません'; end if;
    definition := changed;

    changed := regexp_replace(definition,
      'v_filter := v_filter \|\| format\(\s*'' AND \(vi\.title ILIKE.*?END\);',
      $loop$v_keyword := v_keyword || format(
          ' AND (%s%s)',
          -- % と _ はワイルドカードなので、列の境目をまたがないように列ごとに確かめ直す
          format('s.body LIKE %L', '%' || lower(v_word) || '%') || CASE WHEN v_word ~ '[%_]' THEN format(
            ' AND EXISTS (SELECT 1 FROM unnest(string_to_array(s.body, chr(1))) f WHERE f LIKE %L)',
            '%' || lower(v_word) || '%') ELSE '' END,
          CASE WHEN v_videos IS NULL THEN '' ELSE format(' OR s.video_id = ANY(%L::uuid[])', v_videos) END);$loop$);
    if changed = definition then raise exception 'explore_videos のキーワード条件が見つかりません'; end if;
    definition := changed;

    changed := replace(definition, 'IF v_ranked THEN', keyword_branch);
    if changed = definition then raise exception 'explore_videos の並べ替えの分岐が見つかりません'; end if;

    execute changed;
    hits := hits + 1;
  end loop;
  if hits = 0 then
    raise exception 'explore_videos がありません';
  end if;
end $migration$;

reset statement_timeout;
