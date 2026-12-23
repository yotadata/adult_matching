\set ON_ERROR_STOP on
BEGIN;
CREATE SCHEMA auth;
CREATE FUNCTION auth.uid() RETURNS uuid LANGUAGE sql STABLE AS $$ SELECT nullif(current_setting('test.uid',true),'')::uuid $$;
CREATE TABLE public.videos (
 id uuid PRIMARY KEY, title text, external_id text, thumbnail_url text,
 thumbnail_vertical_url text, product_url text, distribution_code text,
 product_released_at timestamptz, source text, image_urls text[], sample_video_url text,
 has_performer boolean, maker text, series text
);
CREATE TABLE public.video_tags(video_id uuid,tag_id uuid,PRIMARY KEY(video_id,tag_id));
CREATE TABLE public.video_performers(video_id uuid,performer_id uuid,PRIMARY KEY(video_id,performer_id));
CREATE TABLE public.fanza_rankings(video_id uuid,rank integer);
CREATE TABLE public.user_excluded_tags(user_id uuid,tag_id uuid,PRIMARY KEY(user_id,tag_id));
CREATE FUNCTION test_uuid(i integer) RETURNS uuid LANGUAGE sql IMMUTABLE AS $$
 SELECT ('00000000-0000-0000-0000-'||lpad(i::text,12,'0'))::uuid
$$;
INSERT INTO videos
 SELECT test_uuid(i), CASE WHEN i=10 THEN 'special ''quoted'' text' ELSE 'sample '||i END,
 CASE WHEN i=7 THEN NULL ELSE 'ext-'||i END, 'thumb',NULL,'url','code-'||i,
 CASE WHEN i=11 THEN NULL ELSE '2026-01-01'::timestamptz + i*interval '1 day' END,
 CASE WHEN i=8 THEN 'FANZA_ANIME' WHEN i=9 THEN 'FANZA_AMATEUR' ELSE 'FANZA' END,
 ARRAY['img'],CASE WHEN i=6 THEN NULL ELSE 'sample' END,
 i NOT IN (5,9),CASE WHEN i%2=0 THEN 'maker a' ELSE 'maker b' END,
 CASE WHEN i%2=0 THEN 'series a' ELSE 'series b' END
 FROM generate_series(1,12) i;
CREATE INDEX videos_product_released_at_idx ON public.videos(product_released_at DESC);
UPDATE public.videos SET title='sample 人物 12' WHERE id=test_uuid(12);
INSERT INTO video_tags SELECT test_uuid(i),test_uuid(101) FROM generate_series(1,11) i;
INSERT INTO video_tags VALUES (test_uuid(2),test_uuid(102)),(test_uuid(5),test_uuid(102)),(test_uuid(12),test_uuid(102));
INSERT INTO video_performers VALUES (test_uuid(2),test_uuid(201)),(test_uuid(6),test_uuid(201)),(test_uuid(12),test_uuid(201));
INSERT INTO fanza_rankings VALUES (test_uuid(2),10),(test_uuid(2),1),(test_uuid(8),2),(test_uuid(4),3),(test_uuid(11),NULL);
-- Make tag 101 a high-frequency tag and tag 102 a low-frequency tag.
INSERT INTO video_tags SELECT test_uuid(12),test_uuid(i) FROM generate_series(1000,1099) i;
-- Equal ranks with distinct release dates exercise the secondary ordering.
INSERT INTO fanza_rankings VALUES (test_uuid(4),1);
ANALYZE public.video_tags;
DO $$
DECLARE high_freq real; low_freq real;
BEGIN
 SELECT s.most_common_freqs[array_position(s.most_common_vals::text::uuid[], test_uuid(101))],
        s.most_common_freqs[array_position(s.most_common_vals::text::uuid[], test_uuid(102))]
 INTO high_freq,low_freq
 FROM pg_catalog.pg_stats s WHERE schemaname='public' AND tablename='video_tags'
   AND attname='tag_id' AND NOT inherited;
 IF coalesce(high_freq,0)<0.05 OR coalesce(low_freq,0)>=0.05 THEN
   RAISE EXCEPTION 'Fixture must cover both rank paths: %, %',high_freq,low_freq;
 END IF;
END;
$$;
INSERT INTO user_excluded_tags VALUES (test_uuid(301),test_uuid(102));
CREATE OR REPLACE FUNCTION public.explore_videos_reference(p_query text DEFAULT NULL::text, p_tag_id uuid DEFAULT NULL::uuid, p_performer_id uuid DEFAULT NULL::uuid, p_limit integer DEFAULT 20, p_offset integer DEFAULT 0, p_maker text DEFAULT NULL::text, p_series text DEFAULT NULL::text)
 RETURNS json
 LANGUAGE plpgsql
 SECURITY DEFINER
AS $function$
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
$function$
;
\ir ../../supabase/migrations/20261223000000_optimize_explore_videos.sql
ALTER FUNCTION public.explore_videos(text,uuid,uuid,integer,integer,text,text) RENAME TO explore_videos_previous;
\ir ../../supabase/migrations/20261223013000_explore_rank_early_stop.sql
ALTER FUNCTION public.explore_videos(text,uuid,uuid,integer,integer,text,text) RENAME TO explore_videos_rank_early;
\ir ../../supabase/migrations/20261223020000_explore_short_keyword_date_index.sql
CREATE TEMP TABLE cases(q text,tag uuid,performer uuid,lim int,off int,maker text,series text);
INSERT INTO cases VALUES
 (NULL,NULL,NULL,20,0,NULL,NULL),
 (NULL,test_uuid(101),NULL,1,0,NULL,NULL),
 (NULL,test_uuid(101),NULL,20,0,NULL,NULL),
 (NULL,test_uuid(101),NULL,21,0,NULL,NULL),
 (NULL,test_uuid(101),NULL,3,0,NULL,NULL),
 (NULL,test_uuid(101),NULL,3,2,NULL,NULL),
 (NULL,test_uuid(102),NULL,20,0,NULL,NULL),
 (NULL,test_uuid(999),NULL,20,0,NULL,NULL),
 ('s',NULL,NULL,3,0,NULL,NULL),
 ('sa',NULL,NULL,20,0,NULL,NULL),
 ('11',NULL,NULL,20,0,NULL,NULL),
 ('人',NULL,NULL,20,0,NULL,NULL),
 ('人物',NULL,NULL,20,0,NULL,NULL),
 ('qz',NULL,NULL,20,0,NULL,NULL),
 ('s',NULL,NULL,20,2,NULL,NULL),
 ('sa',test_uuid(101),NULL,20,0,NULL,NULL),
 ('_',NULL,NULL,20,0,NULL,NULL),
 ('sample',NULL,NULL,3,0,NULL,NULL),
 ('sample',NULL,NULL,3,3,NULL,NULL),
 ('sample　maker a',NULL,NULL,20,0,NULL,NULL),
 ('sample  2',test_uuid(101),NULL,20,0,NULL,NULL),
 ('quoted'' text',NULL,NULL,20,0,NULL,NULL),
 ('%',NULL,NULL,20,0,NULL,NULL),
 ('',NULL,NULL,20,0,NULL,NULL),
 ('   ',NULL,NULL,20,0,NULL,NULL),
 (NULL,NULL,test_uuid(201),20,0,NULL,NULL),
 (NULL,NULL,NULL,20,0,'maker a',NULL),
 (NULL,NULL,NULL,20,0,NULL,'series b'),
 (NULL,test_uuid(101),test_uuid(201),20,0,'maker a','series a'),
 ('sample',test_uuid(101),test_uuid(201),20,0,'maker a','series a'),
 (NULL,test_uuid(101),NULL,0,0,NULL,NULL),
 (NULL,test_uuid(101),NULL,5,100,NULL,NULL),
 (NULL,test_uuid(101),NULL,NULL,2,NULL,NULL),
 (NULL,NULL,NULL,NULL,NULL,NULL,NULL),
 (NULL,test_uuid(101),NULL,5,NULL,NULL,NULL);
DO $$
DECLARE c record; u text; expected jsonb; previous jsonb; rank_early jsonb; actual jsonb; checks int := 0;
BEGIN
 FOREACH u IN ARRAY ARRAY['',test_uuid(301)::text] LOOP
  PERFORM set_config('test.uid',u,true);
  FOR c IN SELECT * FROM cases LOOP
   expected := public.explore_videos_reference(c.q,c.tag,c.performer,c.lim,c.off,c.maker,c.series)::jsonb;
   previous := public.explore_videos_previous(c.q,c.tag,c.performer,c.lim,c.off,c.maker,c.series)::jsonb;
   rank_early := public.explore_videos_rank_early(c.q,c.tag,c.performer,c.lim,c.off,c.maker,c.series)::jsonb;
   actual := public.explore_videos(c.q,c.tag,c.performer,c.lim,c.off,c.maker,c.series)::jsonb;
   IF actual IS DISTINCT FROM expected OR actual IS DISTINCT FROM previous OR actual IS DISTINCT FROM rank_early THEN
    RAISE EXCEPTION 'Mismatch: case %, authenticated %; expected %, got %',c,u<>'',expected,actual;
   END IF;
   checks := checks+1;
  END LOOP;
 END LOOP;
 RAISE NOTICE '% old/new search parity checks passed',checks;
END;
$$;
ROLLBACK;
