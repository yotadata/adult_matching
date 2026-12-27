-- get_videos_feed の「select id from base / base_ids」は戻り値の列 id と区別できず、
-- 新しい DB では column reference "id" is ambiguous で失敗する。
-- 本番の定義はリポジトリと違う可能性があるため、関数を書き直さず DB にある現在の定義を置き換える。
-- 対象の書き方が無い定義（本番で直し済みなど）は変更しない
do $migration$
declare
  fn record;
  definition text;
  patched text;
begin
  for fn in
    select p.oid from pg_proc p where p.pronamespace = 'public'::regnamespace and p.proname = 'get_videos_feed'
  loop
    definition := pg_get_functiondef(fn.oid);
    patched := regexp_replace(definition, '(select\s+)id(\s+from\s+)(base_ids|base)\y', '\1\3.id\2\3', 'gi');
    if patched <> definition then
      execute patched;
    else
      raise notice 'get_videos_feed は置き換える箇所がないため変更しません';
    end if;
  end loop;
end $migration$;
