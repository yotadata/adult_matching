// 公式サイトでの確認の判定と、取得の打ち切りを確かめる。外部には接続しない
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { confirm, confirmedRows } from '../confirm_product_codes/confirm.mjs';
import { judge, pageUrl, parsePage } from '../confirm_product_codes/judge.mjs';

// 実際の作品ページの構造だけを写した架空の HTML
const html = ({ title = '作品A', codes = [['DVD', 'ABC123']], cid = 'abc00123' } = {}) => `<title>${title} | 公式</title>
<div class="p-workPage l-wrap"><h2 class="p-workPage__title">  ${title}  </h2>
<div class="item"><div class="th">品番</div><div class="td">
${codes.map(([m, c]) => `<div class="item -minW"><p><span class="c-tag02">${m}</span>${c}</p></div>`).join('\n')}
</div></div><div class="item"><div class="th">収録時間</div><div class="td"><p><span>DVD</span>120分</p></div></div>
${cid ? `<a href="https://www.dmm.co.jp/digital/videoa/-/detail/=/cid=${cid}/x-002">動画を購入</a>` : ''}
</div></section><section><a href="https://www.dmm.co.jp/digital/videoa/-/detail/=/cid=abc00123/">おすすめ</a></section>`;

const target = { video_id: 'v1', code: 'ABC-123', external_id: 'abc00123', title: '作品A', maker: 'ムーディーズ' };
const status = (o, t = target) => judge(t, parsePage(html(o)));

test('品番の欄の DVD の値と、配信版のリンクを読む', () => {
  assert.deepEqual(parsePage(html({ title: 'A&amp;B', codes: [['DVD', 'ABC123'], ['Blu-ray', '9ABC123']] })), {
    title: 'A&B', codes: [{ media: 'DVD', code: 'ABC123' }, { media: 'Blu-ray', code: '9ABC123' }], digitalCids: ['abc00123'],
  });
});

test('一致の条件', () => {
  assert.equal(status({ title: '違う題名' }), 'confirmed_cid');
  assert.equal(status({ codes: [['DVD', 'ABC124']] }), 'code_mismatch');
  assert.equal(status({ codes: [['Blu-ray', 'ABC123']] }), 'no_dvd_code');
  // おすすめ欄の ID は使わない。作品の欄が別の配信 ID なら、題名が同じでも確認しない
  assert.equal(status({ cid: 'abc00999' }), 'cid_mismatch');
  assert.equal(status({ cid: null }), 'confirmed_title');
  assert.equal(status({ cid: null, title: '別の作品' }), 'title_mismatch');
  assert.equal(judge(target, parsePage('<title>404 | 公式</title>')), 'not_found');
  assert.equal(parsePage('<title>年齢チェック</title>'), null);
});

test('URL は品番のハイフンを除く。対象外のメーカーは作らない', () => {
  assert.equal(pageUrl('エスワン ナンバーワンスタイル', 'SONE-229'), 'https://s1s1s1.com/works/detail/SONE229');
  assert.equal(pageUrl('SODクリエイト', 'ABC-123'), undefined);
});

const run = async (targets, respond, { done = [], limit = 100 } = {}) => {
  const saved = [];
  const fetched = [];
  const waits = [];
  const out = await confirm(targets, done, {
    limit, interval: 5000, save: (r) => saved.push(r), sleep: async (ms) => waits.push(ms), log: () => {},
    fetchImpl: async (url) => { fetched.push(url); return respond(fetched.length); },
  });
  return { ...out, saved, fetched, waits };
};
const many = (n) => Array.from({ length: n }, (_, i) => ({ ...target, video_id: `v${i}` }));
const ok = () => new Response(html());

test('間隔を空け、件数の上限と確認済みを守る', async () => {
  const first = await run(many(3), ok, { limit: 2 });
  assert.equal(first.fetched.length, 2);
  assert.deepEqual(first.waits, [5000]);
  const second = await run(many(3), ok, { done: first.saved });
  assert.equal(second.fetched.length, 1);
});

test('拒否と制限の応答はすぐ止め、ほかの失敗は 5 件続いたら止める。失敗は記録しない', async () => {
  for (const code of [403, 429]) {
    const r = await run(many(3), () => new Response('', { status: code }));
    assert.equal(r.fetched.length, 1);
    assert.ok(r.stopped);
  }
  for (const respond of [() => new Response('', { status: 500 }), () => new Response('', { status: 302 }), () => new Response('?')]) {
    const r = await run(many(9), respond);
    assert.equal(r.fetched.length, 5);
    assert.ok(r.stopped);
    assert.deepEqual(r.saved, []);
  }
});

test('反映するのは、今の候補と同じ内容で確認できた行だけ', async () => {
  const { saved } = await run([target], ok);
  assert.equal(confirmedRows([target], saved).length, 1);
  assert.equal(confirmedRows([{ ...target, code: 'ABC-124' }], saved).length, 0);
  assert.equal(confirmedRows([target], [{ ...saved[0], status: 'cid_mismatch' }]).length, 0);
});
