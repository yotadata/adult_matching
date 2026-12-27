-- explore_videos: fanza_rankings との LEFT JOIN で同一動画が複数 source に登録されている場合に
-- 重複行が生じる不具合を修正。MIN(rank) を相関サブクエリで取得し 1:1 を保証する。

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

  -- フィルターなし: ランキング不要なので fanza_rankings JOIN なし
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

  -- タグのみ: MIN(rank) 相関サブクエリで重複を排除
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
        ORDER BY
          (SELECT MIN(fr.rank) FROM public.fanza_rankings fr WHERE fr.video_id = vi.id) ASC NULLS LAST,
          vi.product_released_at DESC NULLS LAST
        LIMIT p_limit OFFSET p_offset
      ) v
    );
  END IF;

  -- キーワード・女優・メーカー・シリーズ検索: MIN(rank) 相関サブクエリで重複を排除
  v_sql := '
    SELECT json_agg(row_to_json(v))
    FROM (
      SELECT vi.id, vi.title, vi.external_id,
        vi.thumbnail_url, vi.thumbnail_vertical_url,
        vi.product_url, vi.distribution_code, vi.product_released_at,
        vi.source, vi.image_urls, vi.sample_video_url
      FROM public.videos vi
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
        CASE WHEN $1 IS NOT NULL OR $3 IS NOT NULL THEN
          (SELECT MIN(fr.rank) FROM public.fanza_rankings fr WHERE fr.video_id = vi.id)
        END ASC NULLS LAST,
        vi.product_released_at DESC NULLS LAST
      LIMIT $4 OFFSET $5
    ) v';

  EXECUTE v_sql INTO v_result USING p_tag_id, p_performer_id, p_query, p_limit, p_offset, p_maker, p_series;
  RETURN v_result;
END;
$$;

GRANT EXECUTE ON FUNCTION public.explore_videos(text, uuid, uuid, int, int, text, text) TO anon, authenticated;
