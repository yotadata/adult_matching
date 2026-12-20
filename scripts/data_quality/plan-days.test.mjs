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
