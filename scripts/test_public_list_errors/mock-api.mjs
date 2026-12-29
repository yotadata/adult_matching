// 公開リストの RPC を真似る。引数が missing なら not_found、boom なら DB の失敗、それ以外は中身を返す
import { createServer } from 'node:http';

const videos = (n) => Array.from({ length: n }, (_, i) => ({ id: `00000000-0000-4000-8000-00000000000${i}`, title: `作品 ${i}`, section_id: null, sort_order: i }));

createServer((req, res) => {
  let body = '';
  req.on('data', (c) => (body += c));
  req.on('end', () => {
    const args = body ? JSON.parse(body) : {};
    const key = args.p_token ?? args.p_username;
    const send = (status, data) => {
      res.writeHead(status, { 'content-type': 'application/json' });
      res.end(JSON.stringify(data));
    };
    if (key === 'boom') return send(500, { code: '57014', message: 'canceling statement due to statement timeout' });
    if (key === 'missing') return send(200, { error: 'not_found' });
    if (req.url.endsWith('/get_public_list_data')) {
      return send(200, { display_name: 'テスト', title: 'テストのリスト', list_type: 'custom', view_count: 0, like_count: 0, curator_list_count: 1, curator_total_likes: 0, videos: videos(key === 'many' ? 3 : 0), tags: [], performers: [], sections: [] });
    }
    if (req.url.endsWith('/get_user_public_lists')) {
      return send(200, { display_name: 'テスト', username: key, lists: key === 'many' ? [{ id: 'l', token: 'many', title: 'テスト', list_type: 'custom', video_count: 3, thumbnails: [] }] : [] });
    }
    send(200, []);
  });
}).listen(8000);
