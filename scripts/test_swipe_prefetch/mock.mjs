// Supabase の代わりのモック。videos-feed は呼ぶたびに新しい8件を少し遅れて返し、呼び出しを記録する。
import { createServer } from 'node:http';

const BATCH = 8;
const DELAY_MS = 1500;
let calls = [];
let fail = false;
const video = (n) => ({
  id: `30000000-0000-4000-8000-${String(n).padStart(12, '0')}`, title: `work-${n}`, external_id: `abc${n}`,
  video_source: 'FANZA', source: 'popularity', thumbnail_url: null, sample_video_url: null, product_url: null,
  product_released_at: '2026-01-01', image_urls: null, performers: [], tags: [],
});

createServer((req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', '*');
  res.setHeader('Access-Control-Allow-Methods', '*');
  if (req.method === 'OPTIONS') return res.end();
  const send = (status, body) => res.writeHead(status, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
  if (req.url === '/_calls') return send(200, calls);
  if (req.url === '/_reset' || req.url === '/_reset-fail') { calls = []; fail = req.url === '/_reset-fail'; return send(200, {}); }
  if (!req.url.startsWith('/functions/v1/videos-feed')) return send(200, req.url.startsWith('/rest/v1/rpc/') ? null : []);
  let raw = '';
  req.on('data', (c) => { raw += c; });
  req.on('end', () => {
    const n = calls.length;
    calls.push({ excludeIds: JSON.parse(raw || '{}').exclude_ids ?? [] });
    const videos = Array.from({ length: BATCH }, (_, i) => video(n * BATCH + i + 1));
    // 失敗モードでは、2回目（最初の先読み）だけ失敗させる
    if (fail && n === 1) return send(500, { error: 'test' });
    setTimeout(() => send(200, { videos, metadata: {} }), n === 0 ? 0 : DELAY_MS);
  });
}).listen(8000);
