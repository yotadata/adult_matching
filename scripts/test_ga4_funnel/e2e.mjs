import assert from 'node:assert/strict';
import { spawn } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { createServer } from 'node:http';
import { chromium } from 'playwright';

const APP = 'http://localhost:3000';
const VIDEO_ID = '11111111-1111-4111-8111-111111111111';
const TITLE = 'SECRET_WORK_TITLE';
const NAME_A = 'SECRET_DISPLAY_NAME';
const USERS = {
  alice: { id: 'aaaaaaaa-0000-4000-8000-000000000001', name: NAME_A },
  bob: { id: 'bbbbbbbb-0000-4000-8000-000000000002', name: 'SECRET_BOB' },
};
const video = {
  id: VIDEO_ID, external_id: 'x1', title: TITLE, description: 'd', thumbnail_url: null, price: null,
  product_url: 'https://al.fanza.co.jp/?lurl=x&af_id=test-990', affiliate_url: 'https://al.fanza.co.jp/?lurl=x&af_id=test-990',
  product_released_at: null, director: null, series: null, maker: null, label: null, source: 'FANZA',
  video_source: 'FANZA', sample_video_url: null, video_performers: [], video_tags: [], tags: [], performers: [],
};

// ---- 偽の Supabase ----
let failWrites = false;
const b64 = (o) => Buffer.from(JSON.stringify(o)).toString('base64url');
const userOf = (name) => ({
  id: USERS[name].id, aud: 'authenticated', role: 'authenticated', email: `${name}@anon.seihekilab.com`,
  app_metadata: {}, user_metadata: { username: name, display_name: USERS[name].name }, created_at: '2026-01-01T00:00:00Z',
});
const sessionOf = (name) => {
  const exp = Math.floor(Date.now() / 1000) + 3600;
  return {
    access_token: `${b64({ alg: 'HS256', typ: 'JWT' })}.${b64({ sub: USERS[name].id, exp, name })}.sig`,
    token_type: 'bearer', expires_in: 3600, expires_at: exp, refresh_token: `r-${name}`, user: userOf(name),
  };
};
const nameFromToken = (auth = '') => {
  try { return JSON.parse(Buffer.from(auth.split('.')[1], 'base64url')).name; } catch { return undefined; }
};

createServer(async (req, res) => {
  const headers = {
    'Access-Control-Allow-Origin': '*', 'Access-Control-Allow-Headers': '*',
    'Access-Control-Allow-Methods': '*', 'Content-Type': 'application/json',
  };
  const reply = (status, body) => { res.writeHead(status, headers); res.end(body === undefined ? '' : JSON.stringify(body)); };
  if (req.method === 'OPTIONS') return reply(204);
  let raw = '';
  for await (const chunk of req) raw += chunk;
  const body = raw ? JSON.parse(raw) : {};
  const url = new URL(req.url, 'http://mock');
  const p = url.pathname;
  const single = (req.headers.accept ?? '').includes('vnd.pgrst.object');
  const name = nameFromToken(req.headers.authorization);

  if (p === '/auth/v1/signup' || p === '/auth/v1/token') {
    const who = (body.email ?? body.refresh_token ?? '').replace(/^r-/, '').split('@')[0];
    if (!USERS[who] || body.password === 'wrong-password') return reply(400, { error: 'invalid_grant', error_description: 'Invalid login credentials', msg: 'Invalid login credentials' });
    return reply(200, sessionOf(who));
  }
  if (p === '/auth/v1/user') return name ? reply(200, userOf(name)) : reply(401, { msg: 'no user' });
  if (p === '/auth/v1/logout') return reply(204);
  if (p === '/functions/v1/videos-grid' || p === '/functions/v1/videos-feed') {
    return reply(200, { videos: [video], metadata: { swipes_until_next_embed: 99 } });
  }
  if (p.startsWith('/functions/')) return reply(200, {});
  if (p === '/rest/v1/rpc/explore_videos') return reply(200, [video]);
  if (p === '/rest/v1/rpc/get_user_public_lists') {
    const who = body.p_username;
    return reply(200, { user_id: USERS[who].id, display_name: USERS[who].name, username: who, avatar_url: null, bio: null, x_url: null, lists: [] });
  }
  if (p.startsWith('/rest/v1/rpc/')) return reply(200, []);

  const table = p.replace('/rest/v1/', '');
  if (req.method === 'GET' || req.method === 'HEAD') {
    if (table === 'videos') return reply(200, single ? video : [video]);
    if (table === 'public_lists') return reply(200, single ? null : [{ id: 'l1', title: 'my list', token: 't1', list_type: 'custom' }]);
    if (table === 'user_profiles') return reply(200, single ? { is_admin: name === 'bob' } : [{ is_admin: name === 'bob' }]);
    return reply(200, single ? null : []);
  }
  if (failWrites) return reply(400, { code: '23505', message: 'forced failure' });
  return reply(201, single ? { token: 't1' } : []);
}).listen(54999, '127.0.0.1');

// ---- アプリ ----
const app = spawn('npx', ['next', 'start', '-p', '3000'], { stdio: ['ignore', 'ignore', 'inherit'] });
process.on('exit', () => app.kill());
for (let i = 0; ; i++) {
  if (await fetch(APP + '/quiz/about').then(() => true, () => false)) break;
  if (i > 60) throw new Error('app did not start');
  await new Promise((r) => setTimeout(r, 1000));
}

// ---- ブラウザと GA4 の送信内容の記録 ----
const gtagJs = readFileSync('/app/gtag.js', 'utf8');
const hits = [];
const browser = await chromium.launch();
const context = await browser.newContext({ viewport: { width: 1280, height: 900 } });
await context.route('**/*', (route) => {
  const request = route.request();
  const url = new URL(request.url());
  if (url.hostname === 'localhost' || url.hostname === '127.0.0.1') return route.continue();
  if (url.pathname === '/gtag/js') return route.fulfill({ contentType: 'text/javascript', body: gtagJs });
  if (url.pathname.endsWith('/collect')) {
    const shared = Object.fromEntries(url.searchParams);
    for (const line of (request.postData() ?? '').split(/\r?\n/)) {
      const hit = { ...shared, ...Object.fromEntries(new URLSearchParams(line)) };
      if (hit.en) hits.push(hit);
    }
    return route.fulfill({ status: 204, body: '' });
  }
  return route.fulfill({ body: '' });
});
// 初回案内の表示が操作を覆わないようにする
await context.addInitScript(() => localStorage.setItem('onboarding_done', '1'));
const page = await context.newPage();
const errors = [];
page.on('pageerror', (e) => errors.push(e.message));

let mark = 0;
const settle = () => page.waitForTimeout(7000);
/** 直前の区切り以降に送られたイベント */
const since = () => { const out = hits.slice(mark); mark = hits.length; return out; };
const named = (list, en) => list.filter((h) => h.en === en);
const one = (list, en) => {
  const found = named(list, en);
  assert.equal(found.length, 1, `${en} が ${found.length} 件: ${list.map((h) => h.en).join(',')}`);
  return found[0];
};
const loggedIn = (hit, who) => {
  assert.equal(hit.uid, USERS[who].id, `${hit.en} の uid`);
  assert.equal(hit['ep.login_status'], 'logged_in', `${hit.en} の login_status`);
};
const anonymous = (list) => {
  for (const hit of list) {
    assert.ok(!hit.uid, `${hit.en} に uid`);
    assert.equal(hit['ep.login_status'], 'anonymous', `${hit.en} の login_status`);
  }
};

const results = [];
async function test(name, fn) {
  const start = hits.length;
  try {
    await fn();
    results.push(['PASS', name]);
  } catch (error) {
    results.push(['FAIL', name, error.message.split('\n')[0]]);
    if (process.env.DEBUG_HITS) console.log(name, error.message.slice(0, 1200));
    if (process.env.DEBUG_HITS) console.log(name, '\n' + hits.slice(start).map((h) => `  ${h.en} uid=${JSON.stringify(h.uid)} ls=${h['ep.login_status']} pt=${h['ep.page_type']} dt=${h.dt} dl=${h.dl}`).join('\n'));
  }
  mark = hits.length;
}

await test('1 未ログインの作品詳細: page_view と view_item が 1 回ずつ', async () => {
  await page.goto(`${APP}/videos/${VIDEO_ID}`);
  await settle();
  const list = since();
  const pv = one(list, 'page_view');
  assert.equal(pv['ep.page_type'], 'video');
  assert.equal(pv.dt, '性癖ラボ | video');
  const view = one(list, 'view_item');
  assert.equal(view['ep.view_surface'], 'page');
  assert.ok(view.pr1?.includes('idvideo'), `items: ${view.pr1}`);
  anonymous(list);
});

await test('2 未ログインのアフィリエイトクリック: 1 回だけ送られリンクも開く', async () => {
  const [popup] = await Promise.all([context.waitForEvent('page'), page.click('a[data-aff-placement="video_detail_main"]')]);
  await popup.close();
  await settle();
  const list = since();
  const click = one(list, 'affiliate_click');
  assert.equal(click['ep.affiliate_provider'], 'fanza');
  assert.equal(click['ep.click_location'], 'video_detail_main');
  assert.equal(click['ep.placement_id'], 'video_detail_main');
  assert.equal(click['ep.page_type'], 'video');
  anonymous(list);
});

await test('プライバシーポリシー: 未ログインで開け、登録とログインの画面からたどれる', async () => {
  await page.goto(`${APP}/privacy`);
  await page.waitForTimeout(2000);
  assert.equal(new URL(page.url()).pathname, '/privacy');
  await page.getByRole('heading', { level: 1, name: 'プライバシーポリシー' }).waitFor();
  for (const [event, label] of [['open-register-modal', 'に同意して登録します'], ['open-auth-modal', 'に同意してログインします']]) {
    await page.goto(`${APP}/grid`);
    await page.waitForTimeout(1500);
    await page.evaluate((e) => window.dispatchEvent(new Event(e)), event);
    const line = page.locator('p', { hasText: label });
    const [tab] = await Promise.all([context.waitForEvent('page'), line.locator('a[href="/privacy"]').click()]);
    await tab.waitForURL('**/privacy');
    await tab.close();
    assert.ok(await line.isVisible(), '入力画面が閉じた');
  }
  await page.goto(`${APP}/videos/${VIDEO_ID}`);
  await settle();
});

await test('6a 画面内遷移: page_view は 1 回で、page_type は遷移先', async () => {
  await page.locator('a[href="/swipe"]').filter({ visible: true }).first().click();
  await page.waitForURL('**/swipe');
  await settle();
  const pv = one(since(), 'page_view');
  assert.equal(pv['ep.page_type'], 'swipe');
});

await test('3 新規登録: sign_up が 1 回、User-ID 付き。login は出ない', async () => {
  await page.goto(`${APP}/grid`);
  await settle(); since();
  await page.evaluate(() => window.dispatchEvent(new Event('open-register-modal')));
  await page.fill('input[placeholder="例: neko123"]', 'alice');
  await page.fill('input[placeholder="例: ねこ好きさん"]', NAME_A);
  await page.fill('input[placeholder="8文字以上"]', 'password-test-1');
  await page.fill('input[placeholder="パスワード（確認用）"]', 'password-test-1');
  await page.click('button:has-text("登録する")');
  await settle();
  const list = since();
  loggedIn(one(list, 'sign_up'), 'alice');
  assert.equal(named(list, 'login').length, 0);
});

await test('5 再読み込み: login は出ず、page_view に User-ID が付く', async () => {
  await page.reload();
  await settle();
  const list = since();
  loggedIn(one(list, 'page_view'), 'alice');
  assert.equal(named(list, 'login').length, 0);
  assert.equal(named(list, 'sign_up').length, 0);
});

await test('6b ログイン状態の画面内遷移: page_view は 1 回', async () => {
  await page.locator('a[href="/explore"]:visible').first().click();
  await page.waitForURL('**/explore');
  await settle();
  const pv = one(since(), 'page_view');
  loggedIn(pv, 'alice');
  assert.equal(pv['ep.page_type'], 'search');
});

await test('9a お気に入り追加（explore）: 成功で 1 回、失敗では送らない', async () => {
  await page.goto(`${APP}/explore`);
  await page.waitForSelector(`text=${TITLE}`);
  await settle(); since();
  const card = page.locator('div.group').filter({ hasText: TITLE }).first();
  failWrites = true;
  await card.hover();
  await card.locator('button:has(svg.lucide-heart)').click();
  await settle();
  assert.equal(named(since(), 'favorite_add').length, 0);
  failWrites = false;
  await page.reload();
  await page.waitForSelector(`text=${TITLE}`);
  await card.hover();
  await card.locator('button:has(svg.lucide-heart)').click();
  await settle();
  const hit = one(since(), 'favorite_add');
  loggedIn(hit, 'alice');
  assert.equal(hit['ep.favorite_source'], 'explore');
});

await test('9b お気に入り追加（grid のいいね）と詳細モーダルの view_item', async () => {
  await page.goto(`${APP}/grid`);
  await page.waitForSelector('[aria-label="いいね"]', { state: 'attached' });
  await settle(); since();
  const liked = page.locator('[aria-label="いいね"]:visible').first();
  await liked.click({ force: true });
  await settle();
  loggedIn(one(since(), 'favorite_add'), 'alice');
  // いいね直後のレベルアップ表示を閉じる
  const overlay = page.locator('div.fixed.z-\\[9998\\] button').first();
  if (await overlay.isVisible()) await overlay.click();
  await page.locator('div.break-inside-avoid.cursor-pointer:visible').first().click({ position: { x: 20, y: 20 } });
  await settle();
  assert.equal(one(since(), 'view_item')['ep.view_surface'], 'modal');
});

await test('9c お気に入り追加（swipe）: 成功で 1 回、失敗では送らない', async () => {
  for (const fail of [true, false]) {
    failWrites = fail;
    await page.goto(`${APP}/swipe`);
    const like = page.locator('button:visible:has(svg.lucide-heart[width="36"])').first();
    await like.waitFor();
    await settle(); since();
    await like.click();
    await settle();
    const list = since();
    one(list, 'swipe_action');
    if (fail) assert.equal(named(list, 'favorite_add').length, 0);
    else assert.equal(one(list, 'favorite_add')['ep.favorite_source'], 'swipe');
  }
});

await test('8 リストに作品追加: 成功で 1 回、失敗では送らない。URL にリスト名を含めない', async () => {
  const url = `${APP}/explore?add_to_list=l1&list_title=SECRET_LIST_NAME`;
  for (const fail of [true, false]) {
    failWrites = fail;
    await page.goto(url);
    const card = page.locator('div.group').filter({ hasText: TITLE }).first();
    await card.waitFor();
    await card.hover();
    await card.locator('button:has(svg.lucide-plus)').click();
    await settle();
    const list = since();
    if (fail) assert.equal(named(list, 'list_item_add').length, 0);
    else loggedIn(one(list, 'list_item_add'), 'alice');
  }
});

await test('7 リスト作成: 成功で 1 回、失敗では送らない。URL にユーザー ID を含めない', async () => {
  page.on('dialog', (d) => d.accept());
  for (const fail of [true, false]) {
    failWrites = fail;
    await page.goto(`${APP}/u/alice`);
    await page.getByRole('button', { name: /新しいリスト|新規|リストを作成/ }).first().click();
    await page.fill('input[placeholder^="リストのタイトル"]', 'SECRET_LIST_NAME');
    await page.click('button:has-text("作成"):not(:has-text("新"))');
    await settle();
    const list = since();
    if (fail) assert.equal(named(list, 'list_create').length, 0);
    else loggedIn(one(list, 'list_create'), 'alice');
    assert.equal(new URL(one(list, 'page_view').dl).pathname, '/u/_');
  }
});

await test('10 ログアウト: 以後の送信に User-ID が残らない', async () => {
  await page.goto(`${APP}/grid`);
  await settle(); since();
  await page.click('button[title="設定"]');
  await page.click('button:has-text("アカウント設定")');
  await page.click('button:has-text("ログアウト")');
  await page.click('button:has-text("ログアウト")');
  await page.waitForTimeout(3000);
  since();
  await page.goto(`${APP}/videos/${VIDEO_ID}`);
  await settle();
  const list = since();
  one(list, 'page_view');
  anonymous(list);
});

await test('4/11 別アカウントでログイン: login が 1 回、User-ID が切り替わる。失敗時は送らない', async () => {
  await page.goto(`${APP}/grid`);
  await settle(); since();
  await page.evaluate(() => window.dispatchEvent(new Event('open-auth-modal')));
  await page.fill('input[placeholder="登録したユーザーID"]', 'bob');
  await page.fill('input[placeholder="パスワードを入力"]', 'wrong-password');
  await page.click('form button[type="submit"]');
  await settle();
  assert.equal(named(since(), 'login').length, 0);
  await page.fill('input[placeholder="パスワードを入力"]', 'password-test-2');
  await page.click('form button[type="submit"]');
  await settle();
  const list = since();
  loggedIn(one(list, 'login'), 'bob');
  assert.ok(list.every((h) => h.uid !== USERS.alice.id), '前のアカウントの uid');
  await page.reload();
  await settle();
  const pv = one(since(), 'page_view');
  loggedIn(pv, 'bob');
  assert.ok(hits.some((h) => h.uid === USERS.bob.id && h['up.is_operator'] === 'true'), '運営者の印がない');
  const wrong = hits.find((h) => h.uid === USERS.alice.id && h['up.is_operator']);
  assert.equal(wrong, undefined, '運営者でない利用者に印 ' + JSON.stringify(wrong));
});

await test('全送信: 作品名・作品 ID 以外の機微な値を含まない', async () => {
  const text = decodeURIComponent(JSON.stringify(hits));
  for (const word of [TITLE, NAME_A, 'SECRET_BOB', 'SECRET_LIST_NAME', 'anon.seihekilab.com', '/u/alice']) {
    const bad = hits.filter((h) => JSON.stringify(h).includes(word));
    assert.ok(!text.includes(word), `${word}: ${bad.map((h) => `${h.en}`).join()}`);
  }
  for (const h of hits) assert.equal(h['ep.video_id'] ?? h['epn.video_id'], undefined, h.en);
  assert.deepEqual(errors.filter((e) => /gtag|analytics/i.test(e)), []);
});

// 拡張計測（GA4 の画面設定）が自動で送るリンク先。コードからは消せないので内容を表示する
for (const h of hits.filter((h) => h['ep.link_url'])) console.log('自動送信の link_url:', h.en, h['ep.link_url']);
console.log('送信されたイベント:', [...new Set(hits.map((h) => h.en))].join(', '));
await browser.close();
for (const r of results) console.log(r.join(' | '));
process.exit(results.some((r) => r[0] === 'FAIL') ? 1 : 0);
