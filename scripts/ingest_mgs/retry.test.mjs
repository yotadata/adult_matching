import assert from 'node:assert/strict';
import test from 'node:test';
import { failureBreaker, HaltError, withRetry } from './retry.ts';

const failing = (status, times = Infinity) => {
  let calls = 0;
  const request = async () => {
    if (++calls > times) return 'ok';
    throw Object.assign(new Error('x'), status ? { response: { status } } : {});
  };
  return { request, calls: () => calls };
};
const options = { sleep: async () => {} };

test('通信の失敗は 2 回まで試し直す', async () => {
  const twice = failing(null, 2);
  assert.equal(await withRetry(twice.request, options), 'ok');
  const always = failing(null);
  await assert.rejects(withRetry(always.request, options), /x/);
  assert.equal(always.calls(), 3);
});

test('429 と 5xx は試し直さず止め、その他の 4xx は試し直さない', async () => {
  for (const status of [429, 503]) {
    const f = failing(status);
    await assert.rejects(withRetry(f.request, options), HaltError);
    assert.equal(f.calls(), 1);
  }
  const notFound = failing(404);
  await assert.rejects(withRetry(notFound.request, options), (e) => !(e instanceof HaltError));
  assert.equal(notFound.calls(), 1);
});

test('3 件続けて失敗したら打ち切り、成功があれば数え直す', () => {
  const tripped = failureBreaker();
  assert.deepEqual([false, false, true, false, false, false].map((ok) => tripped(ok)), [false, false, false, false, false, true]);
});
