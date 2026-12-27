-- Remote-only migration stub (applied directly to remote)
-- Add is_admin column to user_profiles and RLS policy for admin self-read
ALTER TABLE public.user_profiles
  ADD COLUMN IF NOT EXISTS is_admin boolean NOT NULL DEFAULT false;

DROP POLICY IF EXISTS "Admin read own profile" ON public.user_profiles;
CREATE POLICY "Admin read own profile" ON public.user_profiles
  FOR SELECT USING (auth.uid() = user_id);
