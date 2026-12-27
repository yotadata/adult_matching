import assert from 'node:assert/strict';
import test from 'node:test';
import { buildActressIndex, matchPerformerIds } from './performerMatch.ts';

const index = buildActressIndex([
  { id: 'a', name: '木下ひまり（花沢ひまり）' },
  { id: 'b', name: '森沢かな' },
  { id: 'c', name: 'りん' },
  { id: 'd', name: '亜美' },
  { id: 'e', name: '山田花子' },
  { id: 'f', name: '佐藤愛（山田花子）' },
  { id: 'g', name: '同名花子' },
  { id: 'h', name: '同名花子' },
]);
const match = (...names) => matchPerformerIds(names, index);

test('女優名と別名は紐づける', () => {
  assert.deepEqual(match('森沢かな'), ['b']);
  assert.deepEqual(match('木下ひまり'), ['a']);
  assert.deepEqual(match('花沢ひまり'), ['a']);
  assert.deepEqual(match('森沢 かな', '森沢かな', '亜美'), ['b', 'd']);
});

test('属性・あだ名・紹介文は紐づけない', () => {
  for (const names of [['大学生'], ['りん'], ['？？？'], ['ひな 20歳 ガールズバー店員'],
    ['亜美', '20歳', '音大生'], ['亜美', '？？歳']]) {
    assert.deepEqual(match(...names), [], names.join(' '));
  }
});

test('本名の一致を別名より優先し、同名が複数なら紐づけない', () => {
  assert.deepEqual(match('山田花子'), ['e']);
  assert.deepEqual(match('同名花子'), []);
});
