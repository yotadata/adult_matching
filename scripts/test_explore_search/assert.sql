-- 期待する作品（external_id の末尾の番号）。並びは発売日の新しい順
create function pg_temp.hits(q text) returns text language sql as $$
  select coalesce(string_agg(right(e->>'external_id', 1), ',' order by ord), '')
  from json_array_elements(public.explore_videos(p_query => q)) with ordinality as t(e, ord)
$$;
set role anon;
set statement_timeout = '3s';
do $$
declare c record; got text;
begin
  for c in select * from (values
    ('name',        '架空花子',        '6,3,1'),
    ('name part',   '花子',            '6,3,1'),
    ('name spaced', '架空　花子',      '6,3,1'),
    ('reading',     'かくうはなこ',    '3,1'),
    ('katakana',    'カクウ',          '3,1'),
    ('old name',    '旧見本もも',      '3,2'),
    ('AND title',   '花子 旅行',       '1'),
    ('AND costar',  '花子 さくら',     '3'),
    ('AND none',    '花子 冬',         ''),
    ('repeated',    '花子 花子',       '6,3,1'),
    -- 読みは前方一致
    ('mid reading', 'はなこ',          ''),
    ('one char',    '花',              '6'),
    -- 題名側の % と _ は従来どおりワイルドカード
    ('wildcard',    '__',              '6,4,3,2,1'),
    ('title',       '旅行',            '4,2,1'),
    ('not listed',  '非表示太郎',      '')
  ) as t(label, q, expected)
  loop
    got := pg_temp.hits(c.q);
    if got is distinct from c.expected then
      raise exception 'NG %: "%" expected [%] got [%]', c.label, c.q, c.expected, got;
    end if;
  end loop;
end $$;
