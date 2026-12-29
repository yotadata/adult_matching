import { supabaseAdmin } from '@/lib/supabaseAdmin';

const SITE = 'https://www.seihekilab.com';
const storage = supabaseAdmin.storage.from('seo-sitemaps');
const kinds = ['static','videos','tags','performers','lists','profiles','makers','series','combos'] as const;
type Kind = typeof kinds[number];
type Shard = { kind: Kind; name: string; count: number };
type Manifest = { version: string; generatedAt: string; shards: Shard[] };
const versionRE = /^\d{13}-[0-9a-f-]{36}$/;
const fileRE = /^(static|videos|tags|performers|lists|profiles|makers|series|combos)-\d{3,}\.xml$/;
const xmlHeaders = { 'Content-Type': 'application/xml; charset=utf-8', 'Cache-Control': 'public, max-age=0, s-maxage=300' };
const unavailable = () => new Response('Sitemap temporarily unavailable', { status: 503, headers: { 'Retry-After':'300','Cache-Control':'no-store' } });
async function manifest(): Promise<Manifest> {
  const {data,error}=await storage.download('current.json');
  if(error||!data) throw new Error('Manifest unavailable');
  const m:Manifest=JSON.parse(await data.text());
  if(!versionRE.test(m.version)||!Array.isArray(m.shards)||!m.shards.length||!Number.isFinite(Date.parse(m.generatedAt))||m.shards.some(s=>!kinds.includes(s.kind)||!fileRE.test(s.name)||s.count<1||s.count>10000)) throw new Error('Invalid manifest');
  return m;
}
function index(m:Manifest, shards:Shard[]) {
  const body='<?xml version="1.0" encoding="UTF-8"?>\n<sitemapindex xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">'+shards.map(s=>'<sitemap><loc>'+SITE+'/sitemap/'+m.version+'/'+s.name+'</loc><lastmod>'+new Date(m.generatedAt).toISOString()+'</lastmod></sitemap>').join('')+'</sitemapindex>';
  return new Response(body,{headers:xmlHeaders});
}
export async function sitemapIndex() {
  try { const m=await manifest(); return index(m,m.shards); }
  catch(error){console.error('sitemap index unavailable',error);return unavailable();}
}
export async function sitemapFile(path:string[]) {
  try {
    if(path.length===1 && /^[0-7]\.xml$/.test(path[0])) {
      const m=await manifest(), shards=m.shards.filter(s=>s.kind===kinds[Number(path[0][0])]);
      if(!shards.length) return new Response('No sitemap entries',{status:404,headers:{'Cache-Control':'no-store'}});
      return index(m,shards);
    }
    if(path.length!==2||!versionRE.test(path[0])||!fileRE.test(path[1])) return new Response('Not found',{status:404});
    const {data,error}=await storage.download(path.join('/'));
    if(error||!data) return unavailable();
    return new Response(data,{headers:{...xmlHeaders,'Cache-Control':'public, max-age=86400, s-maxage=86400, immutable'}});
  } catch(error){console.error('sitemap file unavailable',error);return unavailable();}
}
