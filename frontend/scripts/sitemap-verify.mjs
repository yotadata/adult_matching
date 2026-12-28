import { readFile } from 'node:fs/promises';
import { randomUUID } from 'node:crypto';
import { pathToFileURL } from 'node:url';

const site='https://www.seihekilab.com';

export async function verify({all=false,expectedVersion,fetch=globalThis.fetch,attempts=5,waitMs=10000,log=console.log}={}) {
  async function xml(url){
    if(!url.startsWith(site+'/')) throw Error('Unexpected host');
    const r=await fetch(url,{signal:AbortSignal.timeout(30000)});
    if(!r.ok) throw Error(url+' HTTP '+r.status);
    const body=await r.text();
    return {body,cache:r.headers.get('x-vercel-cache')};
  }
  // 目録は CDN に5分残るため、毎回違うクエリを付けて公開中のものを取る
  async function index(){
    const {body}=await xml(site+'/sitemap.xml?verify='+randomUUID());
    if(!body.includes('<sitemapindex')) throw Error('Expected sitemap index');
    return {body,locs:[...body.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m=>m[1])};
  }
  const isExpected=locs=>locs.length>0&&locs.every(u=>u.startsWith(site+'/sitemap/'+expectedVersion+'/'));
  let {body,locs}=await index();
  for(let i=1;expectedVersion&&!isExpected(locs);i++){
    if(i>=attempts) throw Error('Published version is not served: expected '+expectedVersion+', got '+locs[0]);
    await new Promise(resolve=>setTimeout(resolve,waitMs));
    ({body,locs}=await index());
  }
  const date=body.match(/<lastmod>([^<]+)<\/lastmod>/)?.[1];
  if(!date||Date.now()-Date.parse(date)>30*3600000) throw Error('Sitemap is stale');
  if(!locs.length||!locs.some(u=>u.includes('/videos-'))||!locs.some(u=>u.includes('/performers-')))throw Error('Missing required shard');
  const selected=all?locs:[...new Map(locs.map(u=>[u.split('/').at(-1).split('-')[0],u])).values()];
  let total=0;
  for(const url of selected){
    const start=Date.now(), response=await xml(url), count=[...response.body.matchAll(/<loc>/g)].length;
    if(!response.body.includes('<urlset')||count<1||count>10000)throw Error('Invalid XML shard '+url);
    total+=count;
    log(JSON.stringify({url,count,ms:Date.now()-start,cache:response.cache}));
  }
  const result={shards:locs.length,checked:selected.length,checkedUrls:total,generatedAt:date};
  log(JSON.stringify(result));
  return result;
}

async function main(){
  const file=process.argv.find(a=>a.startsWith('--expect-file='))?.slice('--expect-file='.length);
  let expectedVersion;
  if(file!==undefined){
    // 指定したのに読めない場合は、版の確認を飛ばさず失敗させる
    expectedVersion=(await readFile(file,'utf8')).trim();
    if(!expectedVersion) throw Error('Empty version file: '+file);
  }
  await verify({all:process.argv.includes('--all'),expectedVersion});
}
if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) main().catch(e=>{console.error('Sitemap verification failed:',e.message);process.exitCode=1;});
