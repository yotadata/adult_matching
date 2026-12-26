// 指標の定義。定義(対象・分子・分母)を変えるときは DEFINITION_VERSION を上げる。
// 各グループは別のトランザクションで実行し、失敗したグループだけを「計測失敗」にする。
export const DEFINITION_VERSION = 1;
export const START = '2026-09-07'; // date_runs を使う指標の開始日(plan-days.mjs と同じ)

const row = (metric, source, status, numerator, denominator, value) =>
  `json_build_object('metric_id',${metric},'source',${source},'status',${status},'numerator',${numerator},'denominator',${denominator},'value',${value})`;

// 割合の行。分母 0 は「対象なし」
const ratio = (metric, source, num, den) =>
  row(metric, source, `CASE WHEN ${den}>0 THEN 'ok' ELSE 'no_target' END`, num, den, `round((${num})::numeric/nullif(${den},0),4)`);

const dates = `
  today AS (SELECT (now() AT TIME ZONE 'Asia/Tokyo')::date AS d),
  src(source) AS (VALUES ('FANZA'),('FANZA_AMATEUR'),('mgs')),
  done AS (SELECT source, release_date, min(finished_at) AS at FROM ingestion_ops.date_runs WHERE status='success' GROUP BY 1,2)`;

const integrity = (metric, violations, options = {}) => ({
  name: metric,
  metrics: [metric],
  sources: ['all'],
  ...options,
  sql: `WITH c AS (${violations}) SELECT json_agg(${row(`'${metric}'`, "'all'", "'ok'", 'violations', 'NULL', 'violations')}) FROM c`,
});

export const GROUPS = [
  {
    name: 'backlog',
    metrics: ['C1', 'F2'],
    sources: ['FANZA', 'FANZA_AMATEUR', 'mgs'],
    sql: `WITH ${dates},
      days AS (SELECT s.source, g::date AS day FROM src s, today, generate_series(date '${START}', today.d-1, interval '1 day') g),
      p AS (SELECT days.source, count(*) AS total, count(*) FILTER (WHERE done.at IS NULL) AS pending,
              min(days.day) FILTER (WHERE done.at IS NULL) AS oldest
            FROM days LEFT JOIN done ON done.source=days.source AND done.release_date=days.day GROUP BY 1),
      r AS (
        SELECT ${row("'C1'", 'source', "CASE WHEN source='mgs' THEN 'not_measured' ELSE 'ok' END", 'pending', 'total', "CASE WHEN source<>'mgs' THEN pending END")} AS j FROM p
        UNION ALL
        SELECT ${row("'F2'", 'source', "CASE WHEN source='mgs' THEN 'not_measured' ELSE 'ok' END", 'NULL', 'NULL', "CASE WHEN source<>'mgs' THEN coalesce(today.d-oldest,0) END")} FROM p, today)
      SELECT json_agg(j) FROM r`,
  },
  {
    name: 'supply',
    metrics: ['F1', 'F3'],
    sources: ['FANZA', 'FANZA_AMATEUR', 'mgs'],
    // 48 時間の猶予が終わった直近 30 発売日が対象
    sql: `WITH ${dates},
      days AS (SELECT s.source, g::date AS day, (g::date+1)::timestamp AT TIME ZONE 'Asia/Tokyo' AS opened
        FROM src s, today, generate_series(today.d-32, today.d-3, interval '1 day') g),
      p AS (SELECT days.source, count(*) AS total,
          count(*) FILTER (WHERE done.at <= days.opened + interval '48 hours') AS on_time,
          percentile_cont(0.95) WITHIN GROUP (ORDER BY greatest(extract(epoch FROM coalesce(done.at, now())-days.opened),0)/86400) AS p95
        FROM days LEFT JOIN done ON done.source=days.source AND done.release_date=days.day GROUP BY 1),
      r AS (
        SELECT ${ratio("'F1'", 'source', 'on_time', 'total')} AS j FROM p
        UNION ALL
        SELECT ${row("'F3'", 'source', "'ok'", 'NULL', 'total', 'round(p95::numeric,2)')} FROM p)
      SELECT json_agg(j) FROM r`,
  },
  {
    name: 'ranking',
    metrics: ['C2'],
    sources: ['fanza_videoa', 'fanza_videoc'],
    sql: `WITH src(source) AS (VALUES ('fanza_videoa'),('fanza_videoc')),
      p AS (SELECT src.source, count(r.rank) AS total, count(r.video_id) AS resolved
            FROM src LEFT JOIN public.fanza_rankings r ON r.source=src.source GROUP BY 1)
      SELECT json_agg(${ratio("'C2'", 'source', 'resolved', 'total')}) FROM p`,
  },
  {
    name: 'catalog',
    metrics: ['C3', 'K1', 'K2_price', 'K2_images', 'K2_sample', 'K2_duration'],
    sources: ['FANZA', 'FANZA_AMATEUR', 'mgs'],
    // videos の走査は 1 回。K2 は直近 7 日に登録した作品と、その前 28 日の充足率の差(ポイント)
    sql: `WITH ${dates},
      v AS (SELECT source, created_at,
          (nullif(btrim(title),'') IS NULL OR nullif(external_id,'') IS NULL OR product_released_at IS NULL
            OR nullif(thumbnail_url,'') IS NULL OR coalesce(nullif(affiliate_url,''),nullif(product_url,'')) IS NULL) AS missing,
          price IS NOT NULL AS price, coalesce(cardinality(image_urls),0)>0 AS images,
          nullif(sample_video_url,'') IS NOT NULL AS sample, coalesce(duration_seconds,0)>0 AS duration,
          created_at >= now()-interval '7 days' AS cur,
          created_at >= now()-interval '35 days' AND created_at < now()-interval '7 days' AS base
        FROM public.videos),
      a AS (SELECT s.source, count(v.source) AS total, count(*) FILTER (WHERE v.missing) AS missing, max(v.created_at) AS last_created,
          count(*) FILTER (WHERE cur) AS cur_n, count(*) FILTER (WHERE base) AS base_n,
          count(*) FILTER (WHERE cur AND price) AS cur_price, count(*) FILTER (WHERE base AND price) AS base_price,
          count(*) FILTER (WHERE cur AND images) AS cur_images, count(*) FILTER (WHERE base AND images) AS base_images,
          count(*) FILTER (WHERE cur AND sample) AS cur_sample, count(*) FILTER (WHERE base AND sample) AS base_sample,
          count(*) FILTER (WHERE cur AND duration) AS cur_duration, count(*) FILTER (WHERE base AND duration) AS base_duration
        FROM src s LEFT JOIN v USING (source) GROUP BY 1),
      ok AS (SELECT source, max(finished_at) AS at FROM ingestion_ops.date_runs WHERE status='success' GROUP BY 1),
      c3 AS (SELECT a.source, CASE WHEN a.source='mgs' THEN a.last_created ELSE ok.at END AS at FROM a LEFT JOIN ok USING (source)),
      k2 AS (SELECT a.source, x.* FROM a CROSS JOIN LATERAL (VALUES
          ('K2_price', cur_price, base_price), ('K2_images', cur_images, base_images),
          ('K2_sample', cur_sample, base_sample), ('K2_duration', cur_duration, base_duration)) x(metric, cur_ok, base_ok)),
      r AS (
        SELECT ${row("'C3'", 'source', "CASE WHEN at IS NULL THEN 'not_measured' ELSE 'ok' END", 'NULL', 'NULL', 'round((extract(epoch FROM now()-at)/86400)::numeric,2)')} AS j FROM c3
        UNION ALL
        SELECT ${ratio("'K1'", 'source', 'missing', 'total')} FROM a
        UNION ALL
        SELECT ${row('metric', 'k2.source', "CASE WHEN cur_n=0 THEN 'no_target' WHEN base_n=0 THEN 'not_measured' ELSE 'ok' END", 'cur_ok', 'cur_n',
          'CASE WHEN cur_n>0 AND base_n>0 THEN round(100.0*(base_ok::numeric/base_n - cur_ok::numeric/cur_n),2) END')} FROM k2 JOIN a USING (source))
      SELECT json_agg(j) FROM r`,
  },
  // R1 は走査の重さで分ける。1 つにまとめると本番で 25 秒を超えた。
  integrity('R1_flag', `
    SELECT count(*) AS violations FROM public.videos v
    LEFT JOIN (SELECT DISTINCT video_id FROM public.video_performers) p ON p.video_id=v.id
    WHERE v.has_performer IS DISTINCT FROM (p.video_id IS NOT NULL)`),
  integrity('R1_performer_order', `
    SELECT count(*) AS violations FROM public.video_performers vp
    FULL JOIN public.performer_video_order o ON o.video_id=vp.video_id AND o.performer_id=vp.performer_id
    WHERE vp.video_id IS NULL OR o.video_id IS NULL`),
  // 百万行単位の突き合わせなので週 1 回
  integrity('R1_tag_order', `
    SELECT count(*) AS violations FROM public.video_tags vt
    FULL JOIN public.tag_video_order o ON o.video_id=vt.video_id AND o.tag_id=vt.tag_id
    WHERE vt.video_id IS NULL OR o.video_id IS NULL`, { weekly: true }),
  integrity('R1_tag_totals', `
    SELECT count(*) AS violations FROM public.tag_video_totals t
    JOIN (SELECT tag_id, count(*) AS c FROM public.video_tags GROUP BY 1) a USING (tag_id) WHERE a.c<>t.video_count`, { weekly: true }),
  {
    name: 'embeddings',
    metrics: ['E1'],
    sources: ['FANZA', 'FANZA_AMATEUR', 'mgs'],
    // 登録から 48 時間を超え、30 日以内の作品
    sql: `WITH src(source) AS (VALUES ('FANZA'),('FANZA_AMATEUR'),('mgs')),
      p AS (SELECT src.source, count(v.id) AS total,
          count(v.id) FILTER (WHERE EXISTS (SELECT 1 FROM public.video_embeddings e WHERE e.video_id=v.id)) AS embedded
        FROM src LEFT JOIN public.videos v ON v.source=src.source
          AND v.created_at < now()-interval '48 hours' AND v.created_at >= now()-interval '30 days' GROUP BY 1)
      SELECT json_agg(${ratio("'E1'", 'source', 'embedded', 'total')}) FROM p`,
  },
];
