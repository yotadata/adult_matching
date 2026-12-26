import test from 'node:test';
import assert from 'node:assert/strict';
import { showsProductCode, titleHasCode, titleWithCode } from '../../frontend/src/lib/productCode.ts';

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
