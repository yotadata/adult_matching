import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { collect,cursor,build,publish,urlset,SITE,SHARD,QUIZ_TYPE_KEYS } from './sitemap-generate.mjs';
const e=(kind,n)=>Array.from({length:n},(_,i)=>({url:SITE+'/'+kind+'/'+i}));
const groups={static:e('static',1),videos:e('videos',SHARD+1),tags:e('tags',1),performers:e('performers',1),lists:[],profiles:[],makers:[],series:[],combos:[]};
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

// どの表も空で、公開リストとプロフィールだけがある架空の DB
function fakeClient(tables, rpc) {
  const query = rows => { const q = { then: resolve => resolve({ data: rows, error: null }) };
    for (const m of ['select','order','limit','gt','eq','is','in','not']) q[m] = () => q; return q; };
  return { from: t => query(tables[t] ?? []), rpc: async (name, args) => rpc(name, args) };
}
const tables = {
  public_lists: [{id:'1',token:'two',user_id:'u1'},{id:'2',token:'three',user_id:'u2'}],
  profiles: [{user_id:'u1',username:'few'},{user_id:'u2',username:'enough'}],
};

test('作品が 3 件未満の公開リストとプロフィールは載せない', async () => {
  const groups = await collect(fakeClient(tables, (name, args) => ({ error: null, data: name === 'get_public_list_data'
    ? { videos: Array(args.p_token === 'three' ? 3 : 2).fill({}) }
    : { lists: args.p_username === 'enough' ? [{video_count:1},{video_count:2}] : [{video_count:2}] } })));
  assert.deepEqual(groups.lists.map(e => e.url), [SITE+'/list/three']);
  assert.deepEqual(groups.profiles.map(e => e.url), [SITE+'/u/enough']);
});

test('作品数が取れないときは生成を失敗させる', async () => {
  await assert.rejects(collect(fakeClient(tables, () => ({ data: null, error: { message: 'timeout' } }))), /get_public_list_data: timeout/);
});
test('女優×ジャンルは索引の表の行から載せる', async () => {
  const groups = await collect(fakeClient({ performer_tag_index: [{ id: '1', performer_id: 'p', tag_id: 't', content_updated_at: '2026-12-29T00:00:00Z' }] }));
  assert.deepEqual(groups.combos.map(e => e.url), [SITE + '/performers/p/tags/t']);
  assert.ok(groups.combos[0].lastmod.startsWith('2026-12-29'));
});
test('quiz result pages match the quiz types',()=>{
 const source=readFileSync(new URL('../src/app/quiz/data.ts',import.meta.url),'utf8');
 const union=source.match(/export type QuizTypeKey =([^;]+);/)[1];
 assert.deepEqual([...QUIZ_TYPE_KEYS].sort(),[...union.matchAll(/'(\w+)'/g)].map(m=>m[1]).sort());
});
test('static pages include the catalog indexes and quiz pages',async()=>{
 // どの表も空を返すクライアント。固定のページだけが残る
 const query=new Proxy({},{get:(_,key)=>key==='then'?resolve=>resolve({data:[],error:null}):()=>query});
 const urls=(await collect({from:()=>query})).static.map(x=>x.url);
 for(const path of ['/makers','/series','/quiz/about',...QUIZ_TYPE_KEYS.map(k=>'/quiz/result/'+k)]) assert.ok(urls.includes(SITE+path),path);
 assert.equal(QUIZ_TYPE_KEYS.length,16);
});
