-- /explore のキーワード検索を女優名・読み・別名（括弧内の旧名義）にも当てる。
-- 語ごとに、当たる女優の出演作の ID を先に集めて定数の配列にする。
-- EXISTS で書くと題名などのトライグラム索引が使えなくなり、全件走査になるため。
--
-- 本番の定義はリポジトリと違う可能性があるため、関数を書き直さず DB にある現在の定義の
-- キーワードのループだけを置き換える。置き換える箇所が無ければ適用を失敗させる
do $migration$
declare
  fn record;
  definition text;
  old_loop text;
  hits integer := 0;
  new_loop constant text := $new$-- 同じ語の繰り返しは結果が変わらないのに、時間だけかかる
    v_words := ARRAY(SELECT u.w FROM unnest(v_words) WITH ORDINALITY u(w, i) GROUP BY u.w ORDER BY min(u.i));
    DECLARE
      v_total integer := 0; -- 女優の出演作として条件に入れた ID の合計
    BEGIN
    FOREACH v_word IN ARRAY v_words LOOP
      DECLARE
        v_name text := public.kana_normalize(v_word);
        v_key text;
        v_videos uuid[];
      BEGIN
        -- 1 文字は当たる女優が多すぎて絞り込みにならないので、女優は探さない
        IF char_length(v_name) >= 2 THEN
          v_key := replace(replace(replace(v_name, '\', '\\'), '%', '\%'), '_', '\_');
          -- search_key は「名前 読み」。読みは前方一致にする。途中一致だと
          -- 「アナル」のような語が、姓と名をつないだ読みに偶然当たる
          SELECT array_agg(DISTINCT vp.video_id) INTO v_videos
          FROM public.listed_performers lp
          JOIN public.video_performers vp ON vp.performer_id = lp.id
          WHERE split_part(lp.search_key, ' ', 1) LIKE '%' || v_key || '%'
             OR split_part(lp.search_key, ' ', 2) LIKE v_key || '%';
        END IF;
        -- 広く当たる語を並べると SQL が数 MB になり 3 秒を超えるので、合計が上限を超える語は
        -- 女優を探さない（題名などには当たる）。1 人の出演作は多くても数千本
        IF v_total + coalesce(cardinality(v_videos), 0) > 100000 THEN
          v_videos := NULL;
        ELSE
          v_total := v_total + coalesce(cardinality(v_videos), 0);
        END IF;
        v_filter := v_filter || format(
          ' AND (vi.title ILIKE %1$L OR vi.maker ILIKE %1$L OR vi.series ILIKE %1$L OR vi.distribution_code ILIKE %1$L%2$s)',
          '%' || v_word || '%',
          CASE WHEN v_videos IS NULL THEN '' ELSE format(' OR vi.id = ANY(%L::uuid[])', v_videos) END);
      END;
    END LOOP;
    END;$new$;
begin
  for fn in
    select p.oid from pg_proc p where p.pronamespace = 'public'::regnamespace and p.proname = 'explore_videos'
  loop
    definition := pg_get_functiondef(fn.oid);
    old_loop := substring(definition from 'FOREACH v_word IN ARRAY v_words LOOP.*?END LOOP;');
    if old_loop is null or old_loop !~ 'vi\.title ILIKE' then
      raise exception 'explore_videos のキーワード条件が見つかりません';
    end if;
    execute replace(definition, old_loop, new_loop);
    hits := hits + 1;
  end loop;
  if hits = 0 then
    raise exception 'explore_videos がありません';
  end if;
end $migration$;
