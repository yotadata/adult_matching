insert into auth.users (id) values
  ('a0000000-0000-4000-8000-000000000001'), ('a0000000-0000-4000-8000-000000000002');
insert into videos (id, external_id, title, source) values ('b0000000-0000-4000-8000-000000000001', 'v1', 'v1', 'FANZA');
insert into tags (id, name) values ('c0000000-0000-4000-8000-000000000001', 'tag');
insert into performers (id, name) values ('d0000000-0000-4000-8000-000000000001', 'performer');
insert into public_lists (user_id, list_type, token) values ('a0000000-0000-4000-8000-000000000001', 'liked', 'tok');
insert into list_likes (list_id, fingerprint) select id, 'someone' from public_lists where token = 'tok';
