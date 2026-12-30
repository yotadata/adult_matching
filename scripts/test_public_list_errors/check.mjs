import assert from 'node:assert/strict';

const APP = 'http://app:3000';
for (const base of ['/list', '/u']) {
  const ok = await fetch(`${APP}${base}/ok`);
  assert.equal(ok.status, 200, `${base}/ok`);
  assert.match(await ok.text(), new RegExp(`<link rel="canonical" href="https://www\\.seihekilab\\.com${base}/ok"`));
  // 作品が 3 件未満は noindex、3 件以上は索引させる
  for (const [key, robots] of [['ok', 'noindex, follow'], ['many', 'index, follow']]) {
    const html = await (await fetch(`${APP}${base}/${key}`)).text();
    assert.ok(html.includes(`<meta name="robots" content="${robots}"`), `${base}/${key} ${robots}`);
  }
  assert.equal((await fetch(`${APP}${base}/missing`)).status, 404, `${base}/missing`);
  assert.equal((await fetch(`${APP}${base}/boom`)).status, 500, `${base}/boom`);
}
// 公開リストのカードから作品ページへ直接進める（サーバーの HTML にリンクがある）
const list = await (await fetch(`${APP}/list/many`)).text();
assert.ok(list.includes('href="/videos/00000000-0000-4000-8000-000000000000"'), '作品ページへのリンク');
console.log('check ok');
