-- 取得元で取り下げられた属性や、誤って入った値を意図して消す。取り込みは値を消さないので、削除はここで行う。
-- 使い方: psql "$DB" -v ON_ERROR_STOP=1 -v external_id=<ID> -v column=<列名> [-v apply=1] -f clear-attribute.sql
-- apply を付けないと、消す前の値を表示して ROLLBACK する。表示した値は復元に使うので控えておく。
-- 取得元が同じ値を返し続ける場合、次の取り込みで値は戻る。
\if :{?apply}
\else
  \set apply 0
\endif
BEGIN;
SELECT set_config('dq.column', :'column', true), set_config('dq.external_id', :'external_id', true) \g /dev/null
DO $$
DECLARE
  col text := current_setting('dq.column');
  previous text;
  affected int;
BEGIN
  IF col NOT IN ('description','thumbnail_url','thumbnail_vertical_url','preview_video_url','sample_video_url',
                 'product_released_at','duration_seconds','director','series','maker','label','product_url',
                 'affiliate_url','price','image_urls','distribution_code','maker_code') THEN
    RAISE EXCEPTION 'column % cannot be cleared', col;
  END IF;
  EXECUTE format('SELECT %I::text FROM public.videos WHERE external_id = $1 FOR UPDATE', col)
    INTO previous USING current_setting('dq.external_id');
  EXECUTE format('UPDATE public.videos SET %I = NULL WHERE external_id = $1', col)
    USING current_setting('dq.external_id');
  GET DIAGNOSTICS affected = ROW_COUNT;
  IF affected <> 1 THEN RAISE EXCEPTION 'expected 1 row, matched %', affected; END IF;
  RAISE NOTICE 'previous value of %: %', col, coalesce(previous, 'NULL');
END $$;
\if :apply
  COMMIT;
\else
  ROLLBACK;
\endif
