import {test} from 'node:test';
import assert from 'node:assert/strict';
import {planDays,jstYesterday,validDate} from './plan-days.mjs';
test('latest then oldest, and successful source dates skipped independently',()=>{
 const x=planDays({start:'2026-09-07',end:'2026-09-11',maxDays:2,completed:[{source:'FANZA',release_date:'2026-09-07'}]});
 assert.deepEqual(x,[{source:'FANZA',day:'2026-09-11'},{source:'FANZA_AMATEUR',day:'2026-09-11'},{source:'FANZA_AMATEUR',day:'2026-09-07'}]);
});
test('completed days not re-run and no future or invalid dates in planning',()=>{
 assert.deepEqual(planDays({start:'2026-09-07',end:'2026-09-07',completed:['FANZA','FANZA_AMATEUR'].map(source=>({source,release_date:'2026-09-07'}))}),[]);
 assert.equal(validDate('2026-02-30'),false);
 assert.throws(()=>planDays({start:'2026-09-07',end:'2026-09-10',maxDays:15}));
 assert.equal(jstYesterday(new Date('2026-12-20T15:05:00Z')),'2026-12-20');
});
const done=(days,at)=>days.flatMap(release_date=>['FANZA','FANZA_AMATEUR'].map(source=>({source,release_date,last_success:at})));
const days=plan=>[...new Set(plan.map(x=>x.day))];
test('a reserved backlog budget advances old days even while yesterday is pending',()=>{
 const base={start:'2026-09-07',end:'2026-09-20'};
 assert.deepEqual(days(planDays({...base,maxDays:1})),['2026-09-20']);
 assert.deepEqual(days(planDays({...base,maxDays:1,backlogDays:2})),['2026-09-20','2026-09-07','2026-09-08']);
 assert.deepEqual(days(planDays({...base,maxDays:3,backlogDays:0})),['2026-09-20','2026-09-19','2026-09-18']);
});
test('days that keep failing are retried after untried days',()=>{
 const failures=[{source:'FANZA',release_date:'2026-09-07',count:2}];
 assert.deepEqual(days(planDays({start:'2026-09-07',end:'2026-09-20',maxDays:1,backlogDays:1,failures})),['2026-09-20','2026-09-08']);
 assert.deepEqual(days(planDays({start:'2026-09-07',end:'2026-09-10',maxDays:1,backlogDays:1,failures,completed:done(['2026-09-08','2026-09-09','2026-09-10'])})),['2026-09-07']);
});
test('completed days are reconciled 7 and 30 days after release, once each',()=>{
 const run=(last)=>planDays({start:'2026-09-07',end:'2026-09-20',reconcileDays:1,completed:done(['2026-09-07'],last).concat(done(Array.from({length:13},(_, i)=>`2026-09-${String(i+8).padStart(2,'0')}`),'2026-09-21T00:00:00'))});
 assert.deepEqual(run('2026-09-08T04:00:00'),[{source:'FANZA',day:'2026-09-07',kind:'reconcile'},{source:'FANZA_AMATEUR',day:'2026-09-07',kind:'reconcile'}]);
 assert.deepEqual(run('2026-09-15T04:00:00'),[]);
});
test('days never checked against the source total are reconciled, after age-based ones',()=>{
 const rows=(days,verified,last)=>done(days,last).map(x=>({...x,verified}));
 const completed=[...rows(['2026-09-07'],false,'2026-10-20T00:00:00'),...rows(['2026-09-08'],true,'2026-10-20T00:00:00'),...rows(['2026-09-09'],false,'2026-10-20T00:00:00'),...rows(['2026-09-10'],true,'2026-09-11T00:00:00')];
 const base={start:'2026-09-07',end:'2026-09-20',maxDays:1,completed};
 const recon=o=>days(planDays({...base,...o}).filter(x=>x.kind==='reconcile'));
 assert.deepEqual(recon({reconcileDays:3}),['2026-09-10','2026-09-07','2026-09-09']);
 // 1 回失敗した日は先にやり直し、2 回失敗した日は後回しにして他の日を止めない
 assert.deepEqual(recon({reconcileDays:3,failures:[{source:'FANZA',release_date:'2026-09-09',count:1,reconcile_count:1}]}),['2026-09-09','2026-09-10','2026-09-07']);
 assert.deepEqual(recon({reconcileDays:3,failures:[{source:'FANZA',release_date:'2026-09-07',count:2,reconcile_count:2}]}),['2026-09-10','2026-09-09','2026-09-07']);
 // 取り込みの失敗だけなら順番は変わらない
 assert.deepEqual(recon({reconcileDays:3,failures:[{source:'FANZA',release_date:'2026-09-10',count:2,reconcile_count:0}]}),['2026-09-10','2026-09-07','2026-09-09']);
 assert.deepEqual(recon({reconcileDays:0}),[]);
});
test('without a backlog budget, a failed old day does not block the next one',()=>{
 const failures=[{source:'FANZA',release_date:'2026-09-07',count:1}];
 assert.deepEqual(days(planDays({start:'2026-09-07',end:'2026-09-10',maxDays:1,failures,completed:done(['2026-09-09','2026-09-10'])})),['2026-09-08']);
});
