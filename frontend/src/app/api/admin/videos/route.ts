import { NextRequest, NextResponse } from 'next/server';
import { supabaseAdmin } from '@/lib/supabaseAdmin';

async function requireAdmin(req: NextRequest): Promise<string | null> {
  const token = req.headers.get('authorization')?.replace('Bearer ', '');
  if (!token) return null;
  const { data: { user } } = await supabaseAdmin.auth.getUser(token);
  if (!user) return null;
  const { data: profile } = await supabaseAdmin
    .from('user_profiles')
    .select('is_admin')
    .eq('user_id', user.id)
    .single();
  return profile?.is_admin === true ? user.id : null;
}

export async function GET(req: NextRequest) {
  const adminId = await requireAdmin(req);
  if (!adminId) return NextResponse.json({ error: 'Unauthorized' }, { status: 401 });

  const { searchParams } = new URL(req.url);
  const q = searchParams.get('q') ?? '';
  const limit = Math.min(Number(searchParams.get('limit') ?? '20'), 50);

  const query = supabaseAdmin
    .from('videos')
    .select('id, title, external_id, source, image_urls, thumbnail_url, distribution_code, product_released_at, sample_video_url')
    .not('image_urls', 'is', null)
    .order('product_released_at', { ascending: false })
    .limit(limit);

  if (q.trim()) {
    query.ilike('title', `%${q.trim()}%`);
  }

  const { data, error } = await query;
  if (error) return NextResponse.json({ error: error.message }, { status: 500 });

  return NextResponse.json({ videos: data ?? [] });
}
