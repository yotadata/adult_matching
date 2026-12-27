// Supabase の代わりに架空の作品を返すモック。一覧3画面とスワイプのサンプル再生の確認用。
import { createServer } from 'node:http';

const IMG = '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="538"><rect width="800" height="538" fill="#456"/></svg>';
const video = (n, title, source, externalId, sample) => ({
  id: `30000000-0000-4000-8000-00000000000${n}`, title, external_id: externalId, source,
  thumbnail_url: 'http://proxy:8000/img.svg', thumbnail_vertical_url: 'http://proxy:8000/img.svg',
  sample_video_url: sample, product_url: null, affiliate_url: null, product_released_at: '2026-01-01',
  image_urls: null, performers: [], tags: [],
});
const lite = 'https://www.dmm.co.jp/litevideo/x';
const videos = [
  video(1, 'mgs-ok', 'mgs', 'mgs_AAA-001', 'https://sample.mgstage.com/sample/ok.mp4'),
  video(2, 'mgs-nosource', null, 'mgs_AAA-002', 'https://sample.mgstage.com/sample/ok.mp4'),
  video(3, 'mgs-broken', 'mgs', 'mgs_AAA-003', 'https://sample.mgstage.com/sample/broken.mp4'),
  video(4, 'fanza-ok', 'FANZA', 'abc001', lite),
  video(5, 'fanza-nosample', 'FANZA', 'abc002', null),
  { ...video(6, 'fanza-vr', 'FANZA', 'abc003', lite), tags: [{ id: 't', name: 'VR' }] },
];

createServer((req, res) => {
  res.setHeader('Access-Control-Allow-Origin', '*');
  res.setHeader('Access-Control-Allow-Headers', '*');
  res.setHeader('Access-Control-Allow-Methods', '*');
  if (req.method === 'OPTIONS') return res.end();
  if (req.url.startsWith('/img.svg')) return res.writeHead(200, { 'Content-Type': 'image/svg+xml' }).end(IMG);
  // 他の RPC は null（空配列だと画面側が値ありと扱ってしまう）
  let body = req.url.startsWith('/rest/v1/rpc/') ? null : [];
  if (req.url.startsWith('/functions/v1/videos-grid')) {
    body = { videos: videos.map(({ source, ...v }) => ({ ...v, video_source: source, source: 'popularity' })) };
  } else if (req.url.startsWith('/functions/v1/videos-feed')) {
    body = { videos: videos.map(({ source, ...v }) => ({ ...v, video_source: source, source: 'popularity' })), metadata: {} };
  } else if (req.url.startsWith('/rest/v1/rpc/explore_videos')) {
    body = videos;
  } else if (req.url.startsWith('/rest/v1/rpc/get_public_list_data')) {
    body = { list_id: 'l', user_id: 'u', display_name: 'test', username: null, title: 'test', list_type: 'custom',
      view_count: 0, like_count: 0, curator_list_count: 1, curator_total_likes: 0, videos, tags: [], performers: [], sections: [] };
  }
  res.writeHead(200, { 'Content-Type': 'application/json' }).end(JSON.stringify(body));
}).listen(8000);
