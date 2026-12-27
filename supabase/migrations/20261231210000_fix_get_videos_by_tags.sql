-- タグ指定の枠が本番で常に失敗していたのを直す。
-- text[] 版（本番に直接適用されたもの）と uuid[] 版があり、PostgREST がどちらか決められなかった（PGRST203）
DROP FUNCTION IF EXISTS public.get_videos_by_tags(text[], text[], integer);

-- 残す uuid[] 版は、該当する全作品を並べ替えていて本番で最大13秒かかる。
-- タグに該当する作品を先に無作為に抜き出し、条件の確認と情報の組み立てはその分だけにする。
-- 引数と戻り値は変えない
CREATE OR REPLACE FUNCTION public.get_videos_by_tags(tag_ids uuid[], exclude_ids uuid[] DEFAULT '{}'::uuid[], p_limit integer DEFAULT 20)
RETURNS TABLE(id uuid, title text, external_id text, thumbnail_url text, thumbnail_vertical_url text, sample_video_url text, product_url text, product_released_at timestamp with time zone, performers jsonb, tags jsonb, source text, image_urls text[])
LANGUAGE plpgsql
SECURITY DEFINER
AS $function$
BEGIN
  RETURN QUERY
  WITH sampled AS MATERIALIZED (
    -- 後の条件で減る分を見込んで、多めに抜き出す
    SELECT s.video_id
    FROM (SELECT DISTINCT vt.video_id FROM public.video_tags vt WHERE vt.tag_id = ANY(tag_ids)) s
    ORDER BY random()
    LIMIT greatest(p_limit * 20, 600)
  ),
  picked AS MATERIALIZED (
    SELECT v.id AS video_id
    FROM sampled s
    JOIN public.videos v ON v.id = s.video_id
    WHERE v.delisted_at IS NULL AND v.sample_video_url IS NOT NULL
      AND v.source NOT IN ('FANZA_ANIME')
      AND (v.has_performer = true OR v.source = 'FANZA_AMATEUR')
      AND (array_length(exclude_ids, 1) IS NULL OR v.id != ALL(exclude_ids))
      AND NOT EXISTS (
        SELECT 1 FROM public.user_excluded_tags uet
        JOIN public.video_tags vt ON vt.tag_id = uet.tag_id
        WHERE uet.user_id = auth.uid() AND vt.video_id = v.id
      )
    ORDER BY random()
    LIMIT p_limit
  )
  SELECT v.id, v.title, v.external_id,
    v.thumbnail_url, v.thumbnail_vertical_url, v.sample_video_url,
    coalesce(v.affiliate_url, v.product_url), v.product_released_at,
    coalesce((
      SELECT jsonb_agg(jsonb_build_object('id', p.id, 'name', p.name))
      FROM public.video_performers vp JOIN public.performers p ON p.id = vp.performer_id AND p.fanza_actress_id IS NOT NULL
      WHERE vp.video_id = v.id
    ), '[]'::jsonb),
    coalesce((
      SELECT jsonb_agg(jsonb_build_object('id', t.id, 'name', t.name))
      FROM public.video_tags vt JOIN public.tags t ON t.id = vt.tag_id
      LEFT JOIN public.tag_groups tg ON tg.id = t.tag_group_id
      WHERE vt.video_id = v.id AND coalesce(tg.show_in_ui, true)
    ), '[]'::jsonb),
    v.source,
    v.image_urls
  FROM picked
  JOIN public.videos v ON v.id = picked.video_id;
END;
$function$;
