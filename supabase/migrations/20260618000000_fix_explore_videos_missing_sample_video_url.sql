-- explore_videos: sample_video_url がSELECT列に無く、MGS動画でFANZAサンプルが誤って再生される不具合を修正
-- resolveEmbedUrl() は source='mgs' の場合 sampleVideoUrl が無いと埋め込みを解決できず、
-- フロント側の toFanzaEmbedUrl(external_id) フォールバックが発火してしまう（MGSのexternal_idをFANZAのURL形式に当てはめてしまう）。

CREATE OR REPLACE FUNCTION public.explore_videos(
  p_query text DEFAULT NULL,
  p_tag_id uuid DEFAULT NULL,
  p_performer_id uuid DEFAULT NULL,
  p_limit int DEFAULT 20,
  p_offset int DEFAULT 0
)
RETURNS json
LANGUAGE plpgsql SECURITY DEFINER AS $$
BEGIN
  IF p_query IS NULL AND p_tag_id IS NULL AND p_performer_id IS NULL THEN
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

  IF p_tag_id IS NOT NULL AND p_query IS NULL AND p_performer_id IS NULL THEN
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

  RETURN (
    SELECT json_agg(row_to_json(v))
    FROM (
      SELECT vi.id, vi.title, vi.external_id,
        vi.thumbnail_url, vi.thumbnail_vertical_url,
        vi.product_url, vi.distribution_code, vi.product_released_at,
        vi.source, vi.image_urls, vi.sample_video_url
      FROM public.videos vi
      LEFT JOIN public.fanza_rankings fr ON fr.video_id = vi.id
      WHERE vi.external_id IS NOT NULL
        AND (p_query IS NULL
          OR vi.title ILIKE '%' || p_query || '%'
          OR vi.distribution_code ILIKE '%' || p_query || '%')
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
