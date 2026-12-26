import assert from 'node:assert/strict';

const APP = 'http://app:3000';
for (const base of ['/list', '/u']) {
  const ok = await fetch(`${APP}${base}/ok`);
  assert.equal(ok.status, 200, `${base}/ok`);
  assert.match(await ok.text(), new RegExp(`<link rel="canonical" href="https://www\\.seihekilab\\.com${base}/ok"`));
  assert.equal((await fetch(`${APP}${base}/missing`)).status, 404, `${base}/missing`);
  assert.equal((await fetch(`${APP}${base}/boom`)).status, 500, `${base}/boom`);
}
console.log('check ok');
