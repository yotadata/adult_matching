-- explore_videos: メーカー・シリーズも検索対象に追加し、複数単語のAND検索に対応する

CREATE INDEX IF NOT EXISTS videos_maker_trgm_idx
  ON public.videos USING gin (maker gin_trgm_ops);

CREATE INDEX IF NOT EXISTS videos_series_trgm_idx
  ON public.videos USING gin (series gin_trgm_ops);

CREATE OR REPLACE FUNCTION public.explore_videos(
  p_query text DEFAULT NULL,
  p_tag_id uuid DEFAULT NULL,
  p_performer_id uuid DEFAULT NULL,
  p_limit int DEFAULT 20,
  p_offset int DEFAULT 0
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
  -- 全角スペースを半角に統一し、連続スペースを1つにまとめて単語配列化（複数単語AND検索用）
  IF p_query IS NOT NULL AND trim(p_query) <> '' THEN
    v_words := string_to_array(
      regexp_replace(trim(replace(p_query, '　', ' ')), '\s+', ' ', 'g'),
      ' '
    );
  ELSE
    v_words := NULL;
  END IF;

  -- 単語ごとにリテラル展開したILIKE条件を組み立てる（trgmインデックスを使わせるため動的SQL化）
  IF v_words IS NOT NULL THEN
    FOREACH v_word IN ARRAY v_words LOOP
      v_word_conditions := v_word_conditions || format(
        ' AND (vi.title ILIKE %L OR vi.maker ILIKE %L OR vi.series ILIKE %L OR vi.distribution_code ILIKE %L)',
        '%' || v_word || '%', '%' || v_word || '%', '%' || v_word || '%', '%' || v_word || '%'
      );
    END LOOP;
  END IF;

  IF p_query IS NULL AND p_tag_id IS NULL AND p_performer_id IS NULL THEN
    RETURN (
      SELECT json_agg(row_to_json(v))
      FROM (
        SELECT vi.id, vi.title, vi.external_id,
          vi.thumbnail_url, vi.thumbnail_vertical_url,
          vi.product_url, vi.distribution_code, vi.product_released_at,
          vi.source, vi.image_urls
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

  IF p_tag_id IS NOT NULL AND p_query IS NULL AND p_performer_id IS NULL THEN
    RETURN (
      SELECT json_agg(row_to_json(v))
      FROM (
        SELECT vi.id, vi.title, vi.external_id,
          vi.thumbnail_url, vi.thumbnail_vertical_url,
          vi.product_url, vi.distribution_code, vi.product_released_at,
          vi.source, vi.image_urls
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

  -- テキスト検索・パフォーマー検索ブランチ（タイトル・品番・メーカー・シリーズを対象に複数単語AND検索）
  -- 単語条件はリテラル展開済みのため、trgmインデックス(BitmapOr)が使われ高速に検索できる
  v_sql := '
    SELECT json_agg(row_to_json(v))
    FROM (
      SELECT vi.id, vi.title, vi.external_id,
        vi.thumbnail_url, vi.thumbnail_vertical_url,
        vi.product_url, vi.distribution_code, vi.product_released_at,
        vi.source, vi.image_urls
      FROM public.videos vi
      LEFT JOIN public.fanza_rankings fr ON fr.video_id = vi.id
      WHERE vi.external_id IS NOT NULL'
    || v_word_conditions ||
    '
        AND ($1 IS NULL
          OR EXISTS (SELECT 1 FROM public.video_tags vt WHERE vt.video_id = vi.id AND vt.tag_id = $1))
        AND ($2 IS NULL
          OR EXISTS (SELECT 1 FROM public.video_performers vp WHERE vp.video_id = vi.id AND vp.performer_id = $2))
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

  EXECUTE v_sql INTO v_result USING p_tag_id, p_performer_id, p_query, p_limit, p_offset;
  RETURN v_result;
END;
$$;
