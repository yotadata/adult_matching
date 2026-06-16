-- 詳細検索パネル用: タグ・女優名・メーカー・シリーズのサジェストRPCと、explore_videosへのメーカー/シリーズ完全一致フィルタ追加

CREATE INDEX IF NOT EXISTS performers_name_trgm_idx
  ON public.performers USING gin (name gin_trgm_ops);

-- メーカー・シリーズはvideos列が正規化されておらず非DISTINCTのため、巨大テーブル全体への
-- ILIKE+DISTINCTはヒット数の多い語（"愛""人妻"等）でSeq Scanとなり数秒〜タイムアウトする。
-- distinct値だけを持つ小さなマテリアライズドビューを用意し、そちらに対して検索する。
-- 新しいmaker/seriesが増えたら `REFRESH MATERIALIZED VIEW public.video_makers_distinct;`
-- および `video_series_distinct` の再実行が必要（バッチ取り込み後など）。
CREATE MATERIALIZED VIEW IF NOT EXISTS public.video_makers_distinct AS
  SELECT DISTINCT maker AS name FROM public.videos WHERE maker IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS video_makers_distinct_name_idx
  ON public.video_makers_distinct (name);

CREATE MATERIALIZED VIEW IF NOT EXISTS public.video_series_distinct AS
  SELECT DISTINCT series AS name FROM public.videos WHERE series IS NOT NULL;

CREATE UNIQUE INDEX IF NOT EXISTS video_series_distinct_name_idx
  ON public.video_series_distinct (name);

CREATE OR REPLACE FUNCTION public.search_suggestions(
  p_category text,
  p_query text,
  p_limit int DEFAULT 8
)
RETURNS json
LANGUAGE plpgsql SECURITY DEFINER AS $$
DECLARE
  v_pattern text;
  v_sql text;
  v_result json;
BEGIN
  IF p_category NOT IN ('tag', 'performer', 'maker', 'series') THEN
    RAISE EXCEPTION 'invalid category: %', p_category;
  END IF;

  IF p_query IS NULL OR trim(p_query) = '' THEN
    RETURN '[]'::json;
  END IF;

  -- リテラル展開してtrgmインデックス(BitmapOr)を効かせる（バインド変数のままだとSeq Scanでタイムアウトする）
  v_pattern := '%' || trim(p_query) || '%';

  IF p_category = 'tag' THEN
    v_sql := format(
      'SELECT json_agg(row_to_json(t)) FROM (
         SELECT id, name FROM public.tags
         WHERE name ILIKE %L
         ORDER BY name
         LIMIT %L
       ) t',
      v_pattern, p_limit
    );
  ELSIF p_category = 'performer' THEN
    v_sql := format(
      'SELECT json_agg(row_to_json(t)) FROM (
         SELECT id, name FROM public.performers
         WHERE name ILIKE %L
         ORDER BY name
         LIMIT %L
       ) t',
      v_pattern, p_limit
    );
  ELSIF p_category = 'maker' THEN
    v_sql := format(
      'SELECT json_agg(row_to_json(t)) FROM (
         SELECT name FROM public.video_makers_distinct
         WHERE name ILIKE %L
         ORDER BY name
         LIMIT %L
       ) t',
      v_pattern, p_limit
    );
  ELSIF p_category = 'series' THEN
    v_sql := format(
      'SELECT json_agg(row_to_json(t)) FROM (
         SELECT name FROM public.video_series_distinct
         WHERE name ILIKE %L
         ORDER BY name
         LIMIT %L
       ) t',
      v_pattern, p_limit
    );
  END IF;

  EXECUTE v_sql INTO v_result;
  RETURN COALESCE(v_result, '[]'::json);
END;
$$;

GRANT EXECUTE ON FUNCTION public.search_suggestions(text, text, int) TO anon, authenticated;

CREATE OR REPLACE FUNCTION public.explore_videos(
  p_query text DEFAULT NULL,
  p_tag_id uuid DEFAULT NULL,
  p_performer_id uuid DEFAULT NULL,
  p_limit int DEFAULT 20,
  p_offset int DEFAULT 0,
  p_maker text DEFAULT NULL,
  p_series text DEFAULT NULL
)
RETURNS json
LANGUAGE plpgsql SECURITY DEFINER AS $$
DECLARE
  v_words text[];
  v_word text;
  v_word_conditions text := '';
  v_sql text;
  v_result json;
BEGIN
  IF p_query IS NOT NULL AND trim(p_query) <> '' THEN
    v_words := string_to_array(
      regexp_replace(trim(replace(p_query, '　', ' ')), '\s+', ' ', 'g'),
      ' '
    );
  ELSE
    v_words := NULL;
  END IF;

  IF v_words IS NOT NULL THEN
    FOREACH v_word IN ARRAY v_words LOOP
      v_word_conditions := v_word_conditions || format(
        ' AND (vi.title ILIKE %L OR vi.maker ILIKE %L OR vi.series ILIKE %L OR vi.distribution_code ILIKE %L)',
        '%' || v_word || '%', '%' || v_word || '%', '%' || v_word || '%', '%' || v_word || '%'
      );
    END LOOP;
  END IF;

  IF p_query IS NULL AND p_tag_id IS NULL AND p_performer_id IS NULL
     AND p_maker IS NULL AND p_series IS NULL THEN
    RETURN (
      SELECT json_agg(row_to_json(v))
      FROM (
        SELECT vi.id, vi.title, vi.external_id,
          vi.thumbnail_url, vi.thumbnail_vertical_url,
          vi.product_url, vi.distribution_code, vi.product_released_at,
          vi.source, vi.image_urls, vi.sample_video_url
        FROM public.videos vi
        WHERE vi.external_id IS NOT NULL
          AND vi.sample_video_url IS NOT NULL
          AND (vi.has_performer = true OR vi.source = 'FANZA_AMATEUR')
          AND vi.source NOT IN ('FANZA_ANIME')
          AND NOT EXISTS (
            SELECT 1 FROM public.user_excluded_tags uet
            JOIN public.video_tags vt ON vt.tag_id = uet.tag_id
            WHERE vt.video_id = vi.id AND uet.user_id = auth.uid()
          )
        ORDER BY vi.product_released_at DESC NULLS LAST
        LIMIT p_limit OFFSET p_offset
      ) v
    );
  END IF;

  IF p_tag_id IS NOT NULL AND p_query IS NULL AND p_performer_id IS NULL
     AND p_maker IS NULL AND p_series IS NULL THEN
    RETURN (
      SELECT json_agg(row_to_json(v))
      FROM (
        SELECT vi.id, vi.title, vi.external_id,
          vi.thumbnail_url, vi.thumbnail_vertical_url,
          vi.product_url, vi.distribution_code, vi.product_released_at,
          vi.source, vi.image_urls, vi.sample_video_url
        FROM public.video_tags vt
        JOIN public.videos vi ON vi.id = vt.video_id
        LEFT JOIN public.fanza_rankings fr ON fr.video_id = vi.id
        WHERE vt.tag_id = p_tag_id
          AND vi.external_id IS NOT NULL
          AND vi.sample_video_url IS NOT NULL
          AND (vi.has_performer = true OR vi.source = 'FANZA_AMATEUR')
          AND vi.source NOT IN ('FANZA_ANIME')
          AND NOT EXISTS (
            SELECT 1 FROM public.user_excluded_tags uet
            JOIN public.video_tags vt2 ON vt2.tag_id = uet.tag_id
            WHERE vt2.video_id = vi.id AND uet.user_id = auth.uid()
          )
        ORDER BY fr.rank ASC NULLS LAST, vi.product_released_at DESC NULLS LAST
        LIMIT p_limit OFFSET p_offset
      ) v
    );
  END IF;

  v_sql := '
    SELECT json_agg(row_to_json(v))
    FROM (
      SELECT vi.id, vi.title, vi.external_id,
        vi.thumbnail_url, vi.thumbnail_vertical_url,
        vi.product_url, vi.distribution_code, vi.product_released_at,
        vi.source, vi.image_urls, vi.sample_video_url
      FROM public.videos vi
      LEFT JOIN public.fanza_rankings fr ON fr.video_id = vi.id
      WHERE vi.external_id IS NOT NULL'
    || v_word_conditions ||
    '
        AND ($1 IS NULL
          OR EXISTS (SELECT 1 FROM public.video_tags vt WHERE vt.video_id = vi.id AND vt.tag_id = $1))
        AND ($2 IS NULL
          OR EXISTS (SELECT 1 FROM public.video_performers vp WHERE vp.video_id = vi.id AND vp.performer_id = $2))
        AND ($6 IS NULL OR vi.maker = $6)
        AND ($7 IS NULL OR vi.series = $7)
        AND NOT EXISTS (
          SELECT 1 FROM public.user_excluded_tags uet
          JOIN public.video_tags vt ON vt.tag_id = uet.tag_id
          WHERE vt.video_id = vi.id AND uet.user_id = auth.uid()
        )
      ORDER BY
        CASE WHEN $1 IS NOT NULL OR $3 IS NOT NULL THEN fr.rank END ASC NULLS LAST,
        vi.product_released_at DESC NULLS LAST
      LIMIT $4 OFFSET $5
    ) v';

  EXECUTE v_sql INTO v_result USING p_tag_id, p_performer_id, p_query, p_limit, p_offset, p_maker, p_series;
  RETURN v_result;
END;
$$;
