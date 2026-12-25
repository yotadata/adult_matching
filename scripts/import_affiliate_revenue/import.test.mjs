import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, readFileSync, utimesSync, writeFileSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';
import { parseReport, run } from './import.mjs';

const HEADER = '年月日,クリック数,報酬件数,販売金額,獲得報酬,振込予定日';
const report = (...lines) => `\uFEFF${[HEADER, ...lines].join('\r\n')}\r\n`;

function workspace() {
  const root = mkdtempSync(join(tmpdir(), 'import-'));
  const input = join(root, 'input');
  mkdirSync(input);
  const output = join(root, 'output');
  const put = (name, content, time) => {
    writeFileSync(join(input, name), content);
    utimesSync(join(input, name), time, time);
  };
  const summary = () => readFileSync(join(output, 'affiliate_daily_summary.csv'), 'utf8');
  return { input, output, put, summary };
}

test('同じCSVを再実行しても日次集計は変わらない', () => {
  const w = workspace();
  w.put('a.csv', report('2026-12-01,10,1,1980,792,翌月15日'), 1000);
  run(w.input, w.output, 't1');
  const first = w.summary();
  const { runs } = run(w.input, w.output, 't2');
  assert.equal(w.summary(), first);
  assert.equal(runs[0].unchanged, 1);
});

test('同じ日は新しいファイルの値で上書きし、行は増えない', () => {
  const w = workspace();
  w.put('old.csv', report('2026-12-01,10,0,0,0,翌月15日'), 1000);
  w.put('new.csv', report('2026-12-01,12,1,1980,792,翌月15日'), 2000);
  const { summary } = run(w.input, w.output, 't1');
  assert.equal(summary.length, 1);
  assert.equal(summary[0].reward_jpy, 792);
  const again = w.summary();
  run(w.input, w.output, 't2');
  assert.equal(w.summary(), again);
});

test('列構成が違うCSVがあると何も書き出さない', () => {
  const w = workspace();
  w.put('ok.csv', report('2026-12-01,1,0,0,0,翌月15日'), 1000);
  w.put('ng.csv', '年月日,クリック,報酬\n2026-12-01,1,0\n', 2000);
  assert.throws(() => run(w.input, w.output, 't1'), /未対応の列構成/);
  assert.equal(existsSync(join(w.output, 'affiliate_daily_summary.csv')), false);
});

test('不正な値はエラーにする', () => {
  assert.throws(() => parseReport(report('2026-02-30,1,0,0,0,x'), 'a'), /日付が不正/);
  assert.throws(() => parseReport(report('2026-12-01,-1,0,0,0,x'), 'a'), /整数ではありません/);
  assert.throws(() => parseReport(report('2026-12-01,1,0,0,0,x', '2026-12-01,1,0,0,0,x'), 'a'), /重複/);
  assert.throws(() => parseReport(report(), 'a'), /データ行がありません/);
});
