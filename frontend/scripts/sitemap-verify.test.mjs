import test from 'node:test';
import assert from 'node:assert/strict';
import { verify } from './sitemap-verify.mjs';

const SITE='https://www.seihekilab.com';
// versions の順に目録を返す（最後の版は返し続ける）
function fake(versions) {
  const requested=[];
  let served=0;
  const fetch=async url=>{
    requested.push(url);
    const headers={get:()=>null};
    if(url.startsWith(SITE+'/sitemap.xml')) {
      const version=versions[Math.min(served++,versions.length-1)];
      const body='<sitemapindex>'+['videos-001','performers-001'].map(n=>'<sitemap><loc>'+SITE+'/sitemap/'+version+'/'+n+'.xml</loc><lastmod>'+new Date().toISOString()+'</lastmod></sitemap>').join('')+'</sitemapindex>';
      return {ok:true,text:async()=>body,headers};
    }
    return {ok:true,text:async()=>'<urlset><url><loc>'+SITE+'/a</loc></url></urlset>',headers};
  };
  return {fetch,requested};
}
const quiet={waitMs:0,log:()=>{}};

test('目録は毎回違うクエリで取る',async()=>{
  const {fetch,requested}=fake(['old','new']);
  await verify({fetch,expectedVersion:'new',...quiet});
  const indexes=requested.filter(u=>u.startsWith(SITE+'/sitemap.xml?verify='));
  assert.equal(indexes.length,2);
  assert.notEqual(indexes[0],indexes[1]);
});
test('古い版の後に生成した版が返れば、生成した版を検査する',async()=>{
  const {fetch,requested}=fake(['old','new']);
  await verify({fetch,expectedVersion:'new',...quiet});
  const shards=requested.filter(u=>!u.includes('sitemap.xml'));
  assert.equal(shards.length,2);
  assert.ok(shards.every(u=>u.includes('/sitemap/new/')));
});
test('古い版しか返らなければ失敗する',async()=>{
  const {fetch,requested}=fake(['old']);
  await assert.rejects(verify({fetch,expectedVersion:'new',attempts:3,...quiet}),/not served/);
  assert.equal(requested.length,3);
});
test('版を指定しなければ、公開中の版を検査する',async()=>{
  const {fetch}=fake(['old']);
  assert.equal((await verify({fetch,all:true,...quiet})).checked,2);
});
