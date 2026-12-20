const site='https://www.seihekilab.com';
async function xml(url){
  if(!url.startsWith(site+'/')) throw Error('Unexpected host');
  const r=await fetch(url,{signal:AbortSignal.timeout(30000)});
  if(!r.ok) throw Error(url+' HTTP '+r.status);
  const body=await r.text();
  return {body,cache:r.headers.get('x-vercel-cache')};
}
const {body}=await xml(site+'/sitemap.xml');
if(!body.includes('<sitemapindex')) throw Error('Expected sitemap index');
const locs=[...body.matchAll(/<loc>([^<]+)<\/loc>/g)].map(m=>m[1]);
const date=body.match(/<lastmod>([^<]+)<\/lastmod>/)?.[1];
if(!date||Date.now()-Date.parse(date)>30*3600000) throw Error('Sitemap is stale');
if(!locs.length||!locs.some(u=>u.includes('/videos-'))||!locs.some(u=>u.includes('/performers-')))throw Error('Missing required shard');
const selected=process.argv.includes('--all')?locs:[...new Map(locs.map(u=>[u.split('/').at(-1).split('-')[0],u])).values()];
let total=0;
for(const url of selected){
 const start=Date.now(), response=await xml(url), count=[...response.body.matchAll(/<loc>/g)].length;
 if(!response.body.includes('<urlset')||count<1||count>10000)throw Error('Invalid XML shard '+url);
 total+=count;
 console.log(JSON.stringify({url,count,ms:Date.now()-start,cache:response.cache}));
}
console.log(JSON.stringify({shards:locs.length,checked:selected.length,checkedUrls:total,generatedAt:date}));
