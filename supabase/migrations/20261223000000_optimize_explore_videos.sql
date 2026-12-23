-- Avoid per-candidate ranking lookups while retaining explore filters and result shape.
CREATE OR REPLACE FUNCTION public.explore_videos(p_query text DEFAULT NULL::text, p_tag_id uuid DEFAULT NULL::uuid, p_performer_id uuid DEFAULT NULL::uuid, p_limit integer DEFAULT 20, p_offset integer DEFAULT 0, p_maker text DEFAULT NULL::text, p_series text DEFAULT NULL::text)
 RETURNS json
 LANGUAGE plpgsql
 SECURITY DEFINER
AS $function$
DECLARE
  v_words text[];
  v_word text;
  v_filter text := 'vi.external_id IS NOT NULL';
  v_sql text;
  v_result json;
  v_window bigint;
  v_ranked boolean := p_tag_id IS NOT NULL OR p_query IS NOT NULL;
BEGIN
  IF p_limit < 0 THEN RAISE EXCEPTION 'LIMIT must not be negative' USING ERRCODE='2201W'; END IF;
  IF p_offset < 0 THEN RAISE EXCEPTION 'OFFSET must not be negative' USING ERRCODE='2201X'; END IF;
  v_window := CASE WHEN p_limit IS NULL THEN NULL ELSE p_limit::bigint + coalesce(p_offset,0)::bigint END;

  IF p_query IS NOT NULL AND trim(p_query) <> '' THEN
    v_words := string_to_array(regexp_replace(trim(replace(p_query, '　', ' ')), '\s+', ' ', 'g'), ' ');
    FOREACH v_word IN ARRAY v_words LOOP
      v_filter := v_filter || format(
        ' AND (vi.title ILIKE %L OR vi.maker ILIKE %L OR vi.series ILIKE %L OR vi.distribution_code ILIKE %L)',
        '%' || v_word || '%', '%' || v_word || '%', '%' || v_word || '%', '%' || v_word || '%');
    END LOOP;
  END IF;

  -- Keep the original eligibility rule only for the default and tag-only branches.
  IF p_query IS NULL AND p_performer_id IS NULL AND p_maker IS NULL AND p_series IS NULL THEN
    v_filter := v_filter || ' AND vi.sample_video_url IS NOT NULL
      AND (vi.has_performer = true OR vi.source = ''FANZA_AMATEUR'')
      AND vi.source NOT IN (''FANZA_ANIME'')';
  END IF;
  IF p_tag_id IS NOT NULL THEN
    v_filter := v_filter || ' AND EXISTS (SELECT 1 FROM public.video_tags vt WHERE vt.video_id=vi.id AND vt.tag_id=$1)';
  END IF;
  IF p_performer_id IS NOT NULL THEN
    v_filter := v_filter || ' AND EXISTS (SELECT 1 FROM public.video_performers vp WHERE vp.video_id=vi.id AND vp.performer_id=$2)';
  END IF;
  IF p_maker IS NOT NULL THEN v_filter := v_filter || ' AND vi.maker=$6'; END IF;
  IF p_series IS NOT NULL THEN v_filter := v_filter || ' AND vi.series=$7'; END IF;
  IF auth.uid() IS NOT NULL THEN
    v_filter := v_filter || ' AND NOT EXISTS (
      SELECT 1 FROM public.user_excluded_tags uet
      JOIN public.video_tags vt ON vt.tag_id=uet.tag_id
      WHERE vt.video_id=vi.id AND uet.user_id=auth.uid())';
  END IF;

  IF v_ranked THEN
    -- The ranking table is small. Aggregate it once, then use the release-date
    -- index for unranked rows when selective enough. Fetch full rows only after LIMIT.
    v_sql := format($query$
      WITH ranked_ids AS MATERIALIZED (
        SELECT video_id, min(rank) AS rank FROM public.fanza_rankings
        WHERE video_id IS NOT NULL GROUP BY video_id HAVING min(rank) IS NOT NULL
      ), ranked AS MATERIALIZED (
        SELECT vi.id, r.rank, vi.product_released_at FROM ranked_ids r
        JOIN public.videos vi ON vi.id=r.video_id WHERE %1$s
        ORDER BY r.rank ASC NULLS LAST, vi.product_released_at DESC NULLS LAST
        LIMIT $8
      ), unranked AS MATERIALIZED (
        SELECT vi.id, NULL::integer AS rank, vi.product_released_at
        FROM public.videos vi WHERE %1$s
        AND NOT EXISTS (SELECT 1 FROM ranked_ids r WHERE r.video_id=vi.id)
        ORDER BY vi.product_released_at DESC NULLS LAST LIMIT $8
      ), picked AS MATERIALIZED (
        SELECT * FROM (SELECT * FROM ranked UNION ALL SELECT * FROM unranked) a
        ORDER BY rank ASC NULLS LAST, product_released_at DESC NULLS LAST
        LIMIT $4 OFFSET $5
      )
      SELECT json_agg(row_to_json(v)) FROM (
        SELECT vi.id, vi.title, vi.external_id, vi.thumbnail_url, vi.thumbnail_vertical_url,
          vi.product_url, vi.distribution_code, vi.product_released_at, vi.source,
          vi.image_urls, vi.sample_video_url
        FROM picked s JOIN public.videos vi ON vi.id=s.id
        ORDER BY s.rank ASC NULLS LAST,s.product_released_at DESC NULLS LAST
      ) v
    $query$, v_filter);
  ELSE
    v_sql := format($query$
      WITH picked AS MATERIALIZED (
        SELECT vi.id,vi.product_released_at FROM public.videos vi WHERE %s
        ORDER BY vi.product_released_at DESC NULLS LAST LIMIT $4 OFFSET $5
      )
      SELECT json_agg(row_to_json(v)) FROM (
        SELECT vi.id, vi.title, vi.external_id, vi.thumbnail_url, vi.thumbnail_vertical_url,
          vi.product_url, vi.distribution_code, vi.product_released_at, vi.source,
          vi.image_urls, vi.sample_video_url
        FROM picked s JOIN public.videos vi ON vi.id=s.id
        ORDER BY s.product_released_at DESC NULLS LAST
      ) v
    $query$, v_filter);
  END IF;

  EXECUTE v_sql INTO v_result USING p_tag_id,p_performer_id,p_query,p_limit,p_offset,p_maker,p_series,v_window;
  RETURN v_result;
END;
$function$;

