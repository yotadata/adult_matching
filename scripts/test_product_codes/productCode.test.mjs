import test from 'node:test';
import assert from 'node:assert/strict';
import { productCodeFor, productCodeText, showsProductCode, titleHasCode, titleWithCode } from '../../frontend/src/lib/productCode.ts';

test('群は ID の先頭で決まる', () => {
  assert.equal(showsProductCode('0abc'), true);
  assert.equal(showsProductCode('1abc'), false);
  assert.equal(showsProductCode('eabc'), true);
  assert.equal(showsProductCode('fabc'), false);
});

test('作品名に同じ品番があれば足さない', () => {
  for (const title of ['SNOS-408 作品', '作品 snos00408', '【ＳＮＯＳ－４０８】作品', 'SNOS 408']) {
    assert.equal(titleHasCode(title, 'SNOS-408'), true, title);
  }
  for (const title of ['SNOS-4080 作品', 'ASNOS-408', '作品']) {
    assert.equal(titleHasCode(title, 'SNOS-408'), false, title);
  }
  assert.equal(titleWithCode('作品', 'SNOS-408'), 'SNOS-408 作品');
  assert.equal(titleWithCode('作品', null), '作品');
});

const mgs = { id: '0abc', source: 'mgs', maker_code: '300MIUM-001' };

test('MGS は対象群だけ、品番欄の値を出す', () => {
  assert.deepEqual(productCodeFor(mgs, null), { code: '300MIUM-001', mgsCode: null });
  for (const maker_code of ['AAS-001', '00324IDX-026B', '741A005-B01', '022BDSF-539-01']) {
    assert.equal(productCodeFor({ ...mgs, maker_code }, null).code, maker_code, maker_code);
  }
  for (const maker_code of [null, '', '----', 'abc123', '300MIUM001']) {
    assert.equal(productCodeFor({ ...mgs, maker_code }, null), null, String(maker_code));
  }
  assert.equal(productCodeFor({ ...mgs, id: '1abc' }, null), null);
});

test('MGS は、FANZA で裏付けのある短い形を先に出し、元の値も残す', () => {
  const found = productCodeFor({ ...mgs, maker_code: '110AKDL-374' }, 'AKDL-374');
  assert.deepEqual(found, { code: 'AKDL-374', mgsCode: '110AKDL-374' });
  assert.equal(productCodeText(found), 'AKDL-374（MGS品番: 110AKDL-374）');
  assert.equal(titleWithCode('110AKDL-374 作品', found.code), '110AKDL-374 作品');
});

test('MGS 以外は DB が返した品番だけを出し、maker_code は使わない', () => {
  const fanza = { id: '0abc', source: 'FANZA', maker_code: 'SNOS-999' };
  assert.deepEqual(productCodeFor(fanza, 'SNOS-408'), { code: 'SNOS-408', mgsCode: null });
  assert.equal(productCodeFor(fanza, null), null);
  assert.equal(productCodeFor({ ...fanza, id: '1abc' }, 'SNOS-408'), null);
});

test('数字や英字を含む品番も、作品名にあれば足さない', () => {
  assert.equal(titleHasCode('作品 300mium001', '300MIUM-001'), true);
  assert.equal(titleHasCode('作品 1300MIUM-001', '300MIUM-001'), false);
  assert.equal(titleHasCode('作品 MIUM-001', '300MIUM-001'), false);
  assert.equal(titleHasCode('00324IDX-026B 作品', '00324IDX-026B'), true);
  assert.equal(titleHasCode('00324IDX-026 作品', '00324IDX-026B'), false);
  assert.equal(titleHasCode('022BDSF-539-01', '022BDSF-539-01'), true);
  assert.equal(titleHasCode('022BDSF-539-02', '022BDSF-539-01'), false);
});

test('末尾の英字が小文字でも、作品名にあれば足さない', () => {
  assert.equal(titleHasCode('FJIN-093b 作品', 'FJIN-093b'), true);
  assert.equal(titleHasCode('FJIN-093 作品', 'FJIN-093b'), false);
});
