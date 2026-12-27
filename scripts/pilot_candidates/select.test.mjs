import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, readdirSync, readFileSync } from 'node:fs';
import { checkMatches, LOGIC_VERSION, parseCsv, readExclusions, run, select, toCsv } from './select.mjs';

const config = JSON.parse(readFileSync(new URL('./config.json', import.meta.url)));
const row = (key, extra = {}) => Object.fromEntries(Object.entries({
  kind: 'maker', key, maker_key: '', name: key, maker_name: '', works: 100, recent_works: 10, impressions: 0,
  impression_pages: 0, performers: 10, listable_works: 100, sample_works: 100, makers_with_name: 1, ...extra,
}).map(([k, v]) => [k, String(v)]));
const exclusion = (key, extra = {}) => ({ kind: 'maker', key, maker_key: '', excluded_by: 'tester', excluded_at: '2026-01-01', reason: 'test', ...extra });
const rows = [row('ccc', { impressions: 5 }), row('aaa'), row('bbb'), row('ddd', { recent_works: 50 })];
const exclude = (...keys) => readExclusions(keys.map((k) => exclusion(k)), '2026-12-31');

test('同じ入力は、行の順を変えても同じ結果になる', () => {
  const a = select(rows, config, exclude('aaa', 'ccc'));
  const b = select([...rows].reverse(), config, exclude('ccc', 'aaa'));
  assert.deepEqual(a, b);
  assert.deepEqual(a.ranking.map((r) => r.key), ['ccc', 'ddd', 'aaa', 'bbb']); // 同点はキーの順
});

test('除外していない対象を順位の上から選び、除外した分は次の順位が入る', () => {
  const limited = { ...config, limits: { maker: 2, series: 0 } };
  assert.deepEqual(select(rows, limited, new Set()).selected.map((r) => r.key), ['ccc', 'ddd']);
  assert.deepEqual(select(rows, limited, exclude('ddd')).selected.map((r) => r.key), ['ccc', 'aaa']);
});

test('基準日より後の除外は使わない', () => {
  assert.equal(readExclusions([exclusion('aaa', { excluded_at: '2027-01-01' })], '2026-12-31').size, 0);
});

test('不備のある除外の記録は止める', () => {
  for (const bad of [{ reason: '' }, { excluded_by: '' }, { excluded_at: '' }]) {
    assert.throws(() => readExclusions([exclusion('aaa', bad)], '2026-12-31'), undefined, JSON.stringify(bad));
  }
  assert.throws(() => readExclusions([exclusion('aaa'), exclusion('aaa')], '2026-12-31'));
});

test('足切りと欠損値', () => {
  const { ranking } = select([row('aaa', { works: 19, listable_works: 19, sample_works: 19 }), row('bbb', { sample_works: 79 }),
    row('ccc', { performers: '' }), row('ddd')], config, new Set());
  const why = Object.fromEntries(ranking.map((r) => [r.key, r.ineligible_reasons]));
  assert.deepEqual(why, { aaa: 'works', bbb: 'sample', ccc: 'missing_value', ddd: '' });
});

test('重みは設定だけで決まる', () => {
  const only = (m) => ({ ...config, weights: { impressions: 0, recent_works: 0, performers: 0, sample_ratio: 0, [m]: 1 } });
  assert.equal(select(rows, only('recent_works'), new Set()).ranking[0].key, 'ddd');
  assert.throws(() => select(rows, { ...config, weights: { impressions: 1 } }, new Set()));
});

test('CSV は往復しても変わらない', () => {
  const data = [{ a: 'x,y', b: '"q"' }];
  assert.deepEqual(parseCsv(toCsv(['a', 'b'], data)), data);
});

test('保存済みの結果は、保存した入力から同じ内容で作り直せる', () => {
  const root = new URL('../../docs/seo/pilot/runs/', import.meta.url).pathname;
  for (const name of existsSync(root) ? readdirSync(root) : []) {
    // 計算の版が違う結果は、その版のコードで作り直す
    if (JSON.parse(readFileSync(`${root}${name}/manifest.json`, 'utf8')).logic_version !== LOGIC_VERSION) continue;
    for (const [file, text] of Object.entries(run(`${root}${name}`))) {
      assert.equal(readFileSync(`${root}${name}/${file}`, 'utf8'), text, `${name}/${file}`);
    }
  }
});

test('作品 ID が 2 件以上に対応する入力は止める', () => {
  const m = (input, matched, video_id = input) => ({ input, matched, video_id });
  assert.deepEqual(checkMatches([m('a', '1'), m('b', '0', '')]), { input_rows: 2, matched: 1, unmatched: 1 });
  assert.throws(() => checkMatches([m('a', '2')]), /2 件以上/);
  assert.throws(() => checkMatches([m('a', '1'), m('a', '1')]), /重複/);
  assert.throws(() => checkMatches([m('a', '1', 'x'), m('ab', '1', 'x')]), /同じ作品/);
});

test('メーカーの作品の大半を占めるシリーズは除き、名前では除かない', () => {
  const series = (key, works) => row(key, { kind: 'series', maker_key: 'm', works, listable_works: works, sample_works: works });
  const { ranking } = select([row('m', { works: 100 }), series('総集編', 79), series('専属女優', 80)], config, new Set());
  const why = Object.fromEntries(ranking.filter((r) => r.kind === 'series').map((r) => [r.key, r.ineligible_reasons]));
  assert.deepEqual(why, { 総集編: '', 専属女優: 'duplicates_maker' });
});
