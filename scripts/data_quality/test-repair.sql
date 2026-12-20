-- Test only in the isolated CI database. No production credentials.
CREATE TABLE public.videos(id integer PRIMARY KEY, source text, has_performer boolean, created_at timestamptz DEFAULT now());
CREATE TABLE public.video_performers(video_id integer REFERENCES public.videos, performer_id integer, PRIMARY KEY(video_id,performer_id));
CREATE TABLE public.fanza_rankings(source text, updated_at timestamptz);
INSERT INTO public.videos(id,source,has_performer) VALUES (1,'FANZA',false),(2,'mgs',true),(3,'FANZA',null),(4,'FANZA',true),(5,'mgs',false);
INSERT INTO public.video_performers VALUES (1,10),(3,11),(4,12);
\i scripts/data_quality/repair_has_performer.sql
\i scripts/data_quality/repair_has_performer.sql
DO $$ BEGIN
  IF (SELECT count(*) FROM public.videos) <> 5 OR (SELECT count(*) FROM public.video_performers) <> 3 OR
     EXISTS (SELECT 1 FROM public.videos v WHERE has_performer IS DISTINCT FROM EXISTS (SELECT 1 FROM public.video_performers p WHERE p.video_id=v.id)) THEN
    RAISE EXCEPTION 'repair invariant failed';
  END IF;
END $$;
\i scripts/data_quality/audit.sql
