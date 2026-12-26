// 公開リストの RPC を真似る。引数が missing なら not_found、boom なら DB の失敗、それ以外は中身を返す
import { createServer } from 'node:http';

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
      return send(200, { display_name: 'テスト', title: 'テストのリスト', list_type: 'custom', view_count: 0, like_count: 0, curator_list_count: 1, curator_total_likes: 0, videos: [], tags: [], performers: [], sections: [] });
    }
    if (req.url.endsWith('/get_user_public_lists')) {
      return send(200, { display_name: 'テスト', username: 'ok', lists: [] });
    }
    send(200, []);
  });
}).listen(8000);
