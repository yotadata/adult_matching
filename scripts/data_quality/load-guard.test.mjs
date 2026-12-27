import {test} from 'node:test';
import assert from 'node:assert/strict';
import {makeGuardedFetch} from './load-guard.mjs';
test('serial HTTP requests are spaced and 429/503 trips the circuit',async()=>{
  for(const status of [429,503]) {
    let t=0,calls=0;
    const request=makeGuardedFetch({minGapMs:400,now:()=>t,sleep:async ms=>{t+=ms},fetchImpl:async()=>({status:++calls===3?status:200})});
    await request('mock'); await request('mock');
    assert.equal(t,400);
    await assert.rejects(request('mock'));
    await assert.rejects(request('mock'));
    assert.equal(calls,3);
  }
});
test('transport failure is not retried',async()=>{
  let calls=0;
  const request=makeGuardedFetch({sleep:async()=>{},fetchImpl:async()=>{calls++;throw new Error('mock timeout')}});
  await assert.rejects(request('mock')); await assert.rejects(request('mock'));
  assert.equal(calls,1);
});