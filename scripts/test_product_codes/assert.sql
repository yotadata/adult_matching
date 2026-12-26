-- 本番の service_role は RLS を素通しする
alter role service_role bypassrls;
insert into videos (id, external_id, title, source) values (vid(98), 'snos00408', 'a', 'FANZA');
set role service_role;
insert into video_product_codes (video_id, code, source_external_id, rule, rules_version, dvd_content_id)
values (vid(98), 'SNOS-408', 'snos00408', 'FANZA/none/5d-00', 'v1', 'snos408');
reset role;
set role anon;
do $$ begin
  if exists (select 1 from video_product_codes) then raise exception 'anon が候補を読めた'; end if;
end $$;
reset role;
do $$ begin
  begin
    update video_product_codes set kind = 'official';
    raise exception '根拠なしで公式にできた';
  exception when check_violation then null;
  end;
end $$;
update video_product_codes set kind = 'official', official_source_url = 'https://example.invalid/', official_confirmed_at = now();
set role anon;
do $$ begin
  if (select code from video_product_codes where video_id = vid(98)) is distinct from 'SNOS-408' then
    raise exception 'anon が品番を読めない';
  end if;
  begin
    delete from video_product_codes;
    raise exception 'anon が削除できた';
  exception when insufficient_privilege then null;
  end;
end $$;
reset role;
delete from videos where id = vid(98);
do $$ begin
  if exists (select 1 from video_product_codes) then raise exception '作品の削除で品番が残った'; end if;
end $$;
