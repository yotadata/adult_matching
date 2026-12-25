create table public.default_grant_probe (id int);
do $$
declare r text; p text;
begin
  foreach r in array array['anon', 'authenticated'] loop
    assert not has_function_privilege(r, 'public.update_user_features(uuid)', 'execute'), r || ' が集計を実行できる';
    foreach p in array array['insert', 'update', 'delete', 'truncate'] loop
      assert not has_table_privilege(r, 'public.default_grant_probe', p), r || ' に既定の ' || p || ' 権限が付く';
    end loop;
    assert has_table_privilege(r, 'public.default_grant_probe', 'select'), r || ' の読み取り権限が消えた';
  end loop;
  assert has_function_privilege('service_role', 'public.update_user_features(uuid)', 'execute'), 'service_role が実行できない';
  assert has_table_privilege('service_role', 'public.default_grant_probe', 'insert'), 'service_role が書けない';
end $$;
drop table public.default_grant_probe;
