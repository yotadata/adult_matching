import { test } from 'node:test';
import assert from 'node:assert/strict';
import { omitEmptyValues } from './video-upsert.ts';

test('null, undefined, blank strings and empty arrays are removed as keys', () => {
  const out = omitEmptyValues({ a: null, b: undefined, c: '', d: '  \n', e: [] });
  assert.deepEqual(Object.keys(out), []);
});
test('values including zero and false are kept unchanged', () => {
  const input = { title: ' t ', price: 0, flag: false, image_urls: ['u'] };
  assert.deepEqual(omitEmptyValues(input), input);
});
