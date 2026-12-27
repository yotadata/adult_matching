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
  const limit = Math.min(Number(searchParams.get('limit') ?? '30'), 50);
  const sort = searchParams.get('sort') ?? 'newest'; // 'newest' | 'fanza_rank'
  const listId = searchParams.get('list_id') ?? '';

  // リスト絞り込み
  if (listId) {
    const { data: listVideos, error: lvErr } = await supabaseAdmin
      .from('public_list_videos')
      .select('video_id, sort_order')
      .eq('list_id', listId)
      .order('sort_order', { ascending: true });

    if (lvErr) return NextResponse.json({ error: lvErr.message }, { status: 500 });

    const videoIds = (listVideos ?? []).map(r => r.video_id);
    if (videoIds.length === 0) return NextResponse.json({ videos: [] });

    let query = supabaseAdmin
      .from('videos')
      .select('id, title, external_id, source, image_urls, thumbnail_url, distribution_code, product_released_at, sample_video_url')
      .in('id', videoIds);

    if (q.trim()) query = query.ilike('title', `%${q.trim()}%`);

    const { data, error } = await query;
    if (error) return NextResponse.json({ error: error.message }, { status: 500 });

    // リストの sort_order に従って並べ直す
    const ordered = videoIds
      .map(id => (data ?? []).find(v => v.id === id))
      .filter(Boolean);

    return NextResponse.json({ videos: ordered });
  }

  // FANZA人気順
  if (sort === 'fanza_rank') {
    const { data, error } = await supabaseAdmin
      .from('fanza_rankings')
      .select('rank, video:video_id(id, title, external_id, source, image_urls, thumbnail_url, distribution_code, product_released_at, sample_video_url)')
      .not('video_id', 'is', null)
      .order('rank', { ascending: true })
      .limit(limit);

    if (error) return NextResponse.json({ error: error.message }, { status: 500 });

    const videos = (data ?? [])
      .map(r => r.video)
      .filter(Boolean);

    return NextResponse.json({ videos });
  }

  // デフォルト: 最新順
  let query = supabaseAdmin
    .from('videos')
    .select('id, title, external_id, source, image_urls, thumbnail_url, distribution_code, product_released_at, sample_video_url')
    .not('image_urls', 'is', null)
    .order('product_released_at', { ascending: false })
    .limit(limit);

  if (q.trim()) query = query.ilike('title', `%${q.trim()}%`);

  const { data, error } = await query;
  if (error) return NextResponse.json({ error: error.message }, { status: 500 });

  return NextResponse.json({ videos: data ?? [] });
}
