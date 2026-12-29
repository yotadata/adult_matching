import { assertEquals } from "https://deno.land/std@0.224.0/assert/mod.ts"
import { resolveFanzaVrUrl, resolveShareUrl } from "../../frontend/src/lib/videoMeta.ts"

const AF_ID = 'yotadata2-001'
const PAGE = 'https://video.dmm.co.jp/av/content/?id=abc00001'
const WRAPPED = `https://al.fanza.co.jp/?lurl=${encodeURIComponent(PAGE)}&af_id=${AF_ID}&ch=link_tool&ch_id=link`

Deno.test('VR: product_url が無くても external_id から ID 付きURLになる', () => {
  assertEquals(resolveFanzaVrUrl({ externalId: 'abc00001' }), WRAPPED)
  assertEquals(resolveFanzaVrUrl({}), '')
})

Deno.test('VR: 素の product_url はラップする', () => {
  assertEquals(resolveFanzaVrUrl({ productUrl: PAGE, externalId: 'x' }), WRAPPED)
})

Deno.test('VR: アフィリエイト済みURLは二重ラップせず af_id を差し替える', () => {
  for (const host of ['al.fanza.co.jp', 'al.dmm.co.jp', 'al.dmm.com']) {
    const url = new URL(resolveFanzaVrUrl({ productUrl: `https://${host}/?lurl=${encodeURIComponent(PAGE)}&af_id=yotadata2-990&ch=api` }))
    assertEquals(url.host, host)
    assertEquals(url.searchParams.get('af_id'), AF_ID)
    assertEquals(url.searchParams.get('lurl'), PAGE)
  }
})

Deno.test('MGS: MGS のパラメータを付与し FANZA でラップしない', () => {
  const productUrl = 'https://www.mgstage.com/product/product_detail/300MIUM-001/'
  for (const result of [resolveFanzaVrUrl({ productUrl }), resolveShareUrl({ source: 'mgs', productUrl })]) {
    const url = new URL(result)
    assertEquals(url.host, 'www.mgstage.com')
    assertEquals(url.searchParams.get('utm_medium'), 'mgs_affiliate')
  }
  assertEquals(resolveShareUrl({ source: 'mgs', externalId: '300MIUM-001' }), '')
})

Deno.test('共有: FANZA と VR は ID 付きURL', () => {
  assertEquals(resolveShareUrl({ source: 'FANZA', externalId: 'abc00001' }), WRAPPED)
  assertEquals(resolveShareUrl({ source: 'FANZA_AMATEUR', externalId: 'abc00001', isVr: true }), WRAPPED)
  assertEquals(resolveShareUrl({ source: 'FANZA_AMATEUR', productUrl: PAGE }), WRAPPED)
  assertEquals(resolveShareUrl({ source: 'FANZA_AMATEUR', externalId: 'abc00001' }), '')
})

// supabase-js の auth が張るタイマーは停止できないため、リーク検知を外す
Deno.test({ name: 'videos-feed: product_url を返し、VR を除外し、欠けた source を補う', sanitizeOps: false, sanitizeResources: false, fn: async () => {
  const row = (id: string) => ({ id, product_url: `https://example.test/${id}`, score: 0.1, tags: [], performers: [] })
  const responses: Record<string, unknown> = {
    '/auth/v1/user': { id: 'user-1' },
    '/rest/v1/user_video_decisions': [],
    '/rest/v1/video_embeddings': [],
    // すべての経路に VR を1件ずつ混ぜ、video_tags の結果で除外されることを確認する
    '/rest/v1/video_tags': [{ video_id: 'vr-1' }],
    '/rest/v1/videos': [{ id: 'rec-2', source: 'mgs', image_urls: null }],
    '/rest/v1/rpc/get_videos_recommendations': [row('vr-1'), row('rec-1'), row('rec-2')],
    '/rest/v1/rpc/get_videos_by_tags': [row('vr-1'), row('tag-1')],
    '/rest/v1/rpc/get_popular_videos': [row('vr-1'), row('pop-1')],
    '/rest/v1/rpc/get_videos_feed': [row('vr-1'), row('explore-1')],
  }
  const realFetch = globalThis.fetch
  const realServe = Deno.serve
  let handler!: (req: Request) => Promise<Response>
  // 類似作品の応答を遅らせ、人気とランダムがそれを待たずに呼ばれることを確かめる
  const log: string[] = []
  globalThis.fetch = (input: string | URL | Request) => {
    const path = new URL(input instanceof Request ? input.url : input).pathname
    log.push(`start ${path}`)
    const reply = () => { log.push(`end ${path}`); return new Response(JSON.stringify(responses[path] ?? []), { headers: { 'Content-Type': 'application/json' } }) }
    if (path.endsWith('get_videos_recommendations')) return new Promise((resolve) => setTimeout(() => resolve(reply()), 50))
    return Promise.resolve(reply())
  }
  // deno-lint-ignore no-explicit-any
  ;(Deno as any).serve = (h: typeof handler) => { handler = h }
  try {
    Deno.env.set('SUPABASE_URL', 'http://supabase.test')
    Deno.env.set('SUPABASE_ANON_KEY', 'test-anon-key')
    await import('../../supabase/functions/videos-feed/index.ts')
    const res = await handler(new Request('http://localhost/videos-feed', {
      method: 'POST',
      headers: { Authorization: 'Bearer test-token' },
      body: JSON.stringify({ preferred_tag_ids: ['t1'] }),
    }))
    const { videos } = await res.json() as { videos: { id: string; source: string; product_url: string; video_source: string | null }[] }
    assertEquals(videos.some((v) => v.id === 'vr-1'), false)
    assertEquals(videos.find((v) => v.id === 'rec-2')?.video_source, 'mgs')
    assertEquals(
      [...new Set(videos.map((v) => v.source))].sort(),
      ['exploitation', 'exploitation_tag', 'exploration', 'popularity'],
    )
    for (const v of videos) assertEquals(v.product_url, `https://example.test/${v.id}`)
    const recsDone = log.indexOf('end /rest/v1/rpc/get_videos_recommendations')
    for (const name of ['get_popular_videos', 'get_videos_feed']) {
      const started = log.indexOf(`start /rest/v1/rpc/${name}`)
      assertEquals(started >= 0 && started < recsDone, true, `${name} が類似作品の応答を待っている`)
    }
    // 受け取り済みとして送った作品は返さない
    const next = await handler(new Request('http://localhost/videos-feed', {
      method: 'POST',
      headers: { Authorization: 'Bearer test-token' },
      body: JSON.stringify({ exclude_ids: ['rec-1', 'pop-1', 'explore-1'] }),
    }))
    const ids = (await next.json() as { videos: { id: string }[] }).videos.map((v) => v.id)
    assertEquals(ids, ['rec-2'])
  } finally {
    globalThis.fetch = realFetch
    ;(Deno as any).serve = realServe
  }
} })
