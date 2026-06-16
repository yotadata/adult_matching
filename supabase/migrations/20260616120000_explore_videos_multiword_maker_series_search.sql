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
  RETURN (
    SELECT json_agg(row_to_json(v))
    FROM (
      SELECT vi.id, vi.title, vi.external_id,
        vi.thumbnail_url, vi.thumbnail_vertical_url,
        vi.product_url, vi.distribution_code, vi.product_released_at,
        vi.source, vi.image_urls
      FROM public.videos vi
      LEFT JOIN public.fanza_rankings fr ON fr.video_id = vi.id
      WHERE vi.external_id IS NOT NULL
        AND (v_words IS NULL
          OR NOT EXISTS (
            SELECT 1 FROM unnest(v_words) AS w
            WHERE NOT (
              coalesce(vi.title, '') ILIKE '%' || w || '%'
              OR coalesce(vi.maker, '') ILIKE '%' || w || '%'
              OR coalesce(vi.series, '') ILIKE '%' || w || '%'
              OR coalesce(vi.distribution_code, '') ILIKE '%' || w || '%'
            )
          ))
        AND (p_tag_id IS NULL
          OR EXISTS (SELECT 1 FROM public.video_tags vt WHERE vt.video_id = vi.id AND vt.tag_id = p_tag_id))
        AND (p_performer_id IS NULL
          OR EXISTS (SELECT 1 FROM public.video_performers vp WHERE vp.video_id = vi.id AND vp.performer_id = p_performer_id))
        AND NOT EXISTS (
          SELECT 1 FROM public.user_excluded_tags uet
          JOIN public.video_tags vt ON vt.tag_id = uet.tag_id
          WHERE vt.video_id = vi.id AND uet.user_id = auth.uid()
        )
      ORDER BY
        CASE WHEN p_tag_id IS NOT NULL OR p_query IS NOT NULL THEN fr.rank END ASC NULLS LAST,
        vi.product_released_at DESC NULLS LAST
      LIMIT p_limit OFFSET p_offset
    ) v
  );
END;
$$;
