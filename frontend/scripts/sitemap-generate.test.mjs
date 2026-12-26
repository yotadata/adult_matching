import test from 'node:test';
import assert from 'node:assert/strict';
import { cursor,build,publish,urlset,SITE,SHARD } from './sitemap-generate.mjs';
const e=(kind,n)=>Array.from({length:n},(_,i)=>({url:SITE+'/'+kind+'/'+i}));
const groups={static:e('static',1),videos:e('videos',SHARD+1),tags:e('tags',1),performers:e('performers',1),lists:[],profiles:[],makers:[],series:[]};
test('keyset pagination and terminal page',async()=>{
 const rows=[];for await(const r of cursor(async(a)=>a===undefined?[{id:'a'},{id:'b'}]:[{id:'c'}],2)) rows.push(r.id);
 assert.deepEqual(rows,['a','b','c']);
});
test('cursor failure is not swallowed',async()=>{
 await assert.rejects(async()=>{for await(const r of cursor(async()=>[{id:'a'},{id:'a'}],2)) void r;},/Non-monotonic/);
});
test('shards, XML escaping, and count guards',()=>{
 const s=build(groups,null,'version');assert.deepEqual(s.manifest.shards.filter(x=>x.kind==='videos').map(x=>x.count),[10000,1]);
 assert.match(urlset([{url:SITE+'/a&b'}]),/a&amp;b/);
 assert.throws(()=>build({...groups,videos:[]},null,'v'),/Empty/);
 assert.throws(()=>build(groups,{counts:{videos:20000}},'v'),/decrease/);
 assert.throws(()=>build({...groups,tags:groups.static},null,'v'),/duplicate/);
 assert.doesNotThrow(()=>build(groups,{counts:{performers:100}},'v',['performers']));
 assert.throws(()=>build(groups,{counts:{performers:100,videos:20000}},'v',['performers']),/decrease: videos/);
});
test('pointer is last and failed shard preserves previous pointer',async()=>{
 const s=build(groups,null,'version');let order=[];
 await publish({upload:async name=>{order.push(name);return {error:null}}},s);
 assert.equal(order.at(-1),'current.json');
 order=[];await assert.rejects(publish({upload:async name=>{order.push(name);return {error:{message:'failure'}}}},s));
 assert.ok(!order.includes('current.json'));
});

test('メーカー・シリーズは公開がなければ空でよく、あれば分けて出す',()=>{
 assert.ok(!build(groups,undefined,'v').manifest.shards.some(s=>s.kind==='makers'));
 const snapshot=build({...groups,makers:e('makers',2)},{counts:{makers:0}},'v');
 assert.equal(snapshot.manifest.counts.makers,2);
 assert.ok(snapshot.files.has('makers-001.xml'));
});
