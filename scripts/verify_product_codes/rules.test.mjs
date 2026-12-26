import assert from 'node:assert/strict';
import { test } from 'node:test';
import { dvdKeys, normalizeTitle, ruleKey, toCode } from './rules.mjs';

test('配信 ID から品番を作る', () => {
  assert.equal(toCode('snos00408'), 'SNOS-408');
  assert.equal(toCode('h_1165goju00327'), 'GOJU-327');
  assert.equal(toCode('36doks00697'), 'DOKS-697');
  assert.equal(toCode('abc00007'), 'ABC-007');
  assert.equal(toCode('h_005bc00001ai'), null);
  assert.equal(ruleKey('FANZA', 'h_086abc01234'), 'FANZA/h_/5d-0');
});

test('DVD の商品 ID を比べられる形にする', () => {
  for (const cid of ['snos408', 'tksnos408', '9snos408', 'snos408bod', 'snos408re']) assert.ok(dvdKeys(cid).includes('SNOS-408'), cid);
  assert.ok(dvdKeys('h_139doks697').includes('DOKS-697'));
  assert.ok(dvdKeys('n_650shmo209').includes('SHMO-209'));
  assert.ok(dvdKeys('h_254tkbn024').includes('TKBN-024'));
  assert.ok(!dvdKeys('gtj173').includes('GTJK-173'));
});

test('題名の表記の違いを吸収する', () => {
  assert.equal(normalizeTitle('【FANZA限定】テスト 作品！'), normalizeTitle('テスト作品'));
});
