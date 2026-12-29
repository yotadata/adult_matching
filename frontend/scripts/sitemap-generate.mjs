import { randomUUID } from 'node:crypto';
import { writeFile } from 'node:fs/promises';
import { pathToFileURL } from 'node:url';
import { isIndexable, profileVideoCount } from '../src/lib/indexing.mjs';

export const SITE = 'https://www.seihekilab.com';
export const BUCKET = 'seo-sitemaps';
export const SHARD = 10000;
const PAGE = 1000;
const KEYS = ['static','videos','tags','performers','lists','profiles','makers','series','combos'];
// 診断の 16 タイプ（src/app/quiz/data.ts の QuizTypeKey と同じ。テストで突き合わせる）
export const QUIZ_TYPE_KEYS = ['spnc','spnw','senc','senw','spxc','spxw','sexc','sexw','mpnc','mpnw','menc','menw','mpxc','mpxw','mexc','mexw'];
export const escapeXml = value => String(value).replace(/[&<>"']/g, c => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&apos;'}[c]));
export function urlset(entries) {
  return '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n'+entries.map(({url,lastmod}) => '<url><loc>'+escapeXml(url)+'</loc>'+(lastmod?'<lastmod>'+escapeXml(lastmod)+'</lastmod>':'')+'</url>').join('\n')+'\n</urlset>\n';
}
export function date(value) {
  if (!value) return undefined;
  const d = new Date(value);
  return Number.isFinite(d.getTime()) && d.getTime() <= Date.now() ? d.toISOString() : undefined;
}
export async function* cursor(fetchPage, pageSize = PAGE) {
  let after;
  for (;;) {
    const rows = await fetchPage(after, pageSize);
    if (!Array.isArray(rows) || rows.length > pageSize) throw Error('Invalid page');
    if (!rows.length) return;
    for (const row of rows) {
      if (typeof row.id !== 'string' || (after && row.id <= after)) throw Error('Non-monotonic cursor');
      after = row.id;
      yield row;
    }
    if (rows.length < pageSize) return;
  }
}
function checked(result, label) {
  if (result.error) throw Error(label+': '+result.error.message);
  return result.data;
}
function scan(client, table, fields, filter = q => q) {
  return cursor(async (after, size) => {
    let q = filter(client.from(table).select(fields)).order('id',{ascending:true}).limit(size);
    if (after) q = q.gt('id',after);
    return checked(await q, table);
  });
}
const entry = (path, lastmod) => ({url:SITE+path,lastmod:date(lastmod)});
const segment = v => encodeURIComponent(v);
export async function collect(client) {
  const groups = Object.fromEntries(KEYS.map(k => [k,[]]));
  groups.static = ['/','/grid','/swipe','/quiz','/quiz/about','/quiz/characters',...QUIZ_TYPE_KEYS.map(k => '/quiz/result/'+k),'/tags','/performers','/makers','/series'].map(p => entry(p));
  for await (const v of scan(client,'videos','id',q=>q.is('delisted_at',null))) groups.videos.push(entry('/videos/'+segment(v.id)));
  // 作品が無いジャンルのページは 404 なので載せない
  for await (const t of scan(client,'tags','id,tag_video_totals!inner(video_count)',q=>q.gt('tag_video_totals.video_count',0))) groups.tags.push(entry('/tags/'+segment(t.id)));
  for await (const p of scan(client,'listed_performers','id')) groups.performers.push(entry('/performers/'+segment(p.id)));
  // 公開中のメーカー・シリーズだけ。lastmod は一覧が変わった日
  for (const [group,kind] of [['makers','maker'],['series','series']]) {
    for await (const e of scan(client,'catalog_entities','id,catalog_stats!inner(content_updated_at)',q=>q.eq('kind',kind).eq('status','published'))) {
      groups[group].push(entry('/'+group+'/'+segment(e.id),e.catalog_stats.content_updated_at));
    }
  }
  // 女優×ジャンルは、検索に出す条件を満たす組み合わせだけが表にある
  for await (const c of scan(client,'performer_tag_index','id,performer_id,tag_id,content_updated_at')) {
    groups.combos.push(entry('/performers/'+segment(c.performer_id)+'/tags/'+segment(c.tag_id),c.content_updated_at));
  }
  const users = new Set();
  for await (const l of scan(client,'public_lists','id,token,user_id,updated_at',q=>q.eq('is_active',true))) {
    // ページが noindex にする条件と同じになるよう、ページと同じ DB 関数で数える
    if (l.token) {
      const data = checked(await client.rpc('get_public_list_data',{p_token:l.token}),'get_public_list_data');
      if (isIndexable(data?.videos?.length ?? 0)) groups.lists.push(entry('/list/'+segment(l.token),l.updated_at));
    }
    if (l.user_id) users.add(l.user_id);
  }
  const ids = [...users].sort();
  for (let i=0;i<ids.length;i+=100) {
    const rows = checked(await client.from('profiles').select('username,user_id').in('user_id',ids.slice(i,i+100)).not('username','is',null),'profiles');
    for (const p of rows) {
      if (!p.username) continue;
      const data = checked(await client.rpc('get_user_public_lists',{p_username:p.username}),'get_user_public_lists');
      if (isIndexable(profileVideoCount(data?.lists ?? []))) groups.profiles.push(entry('/u/'+segment(p.username)));
    }
  }
  return groups;
}
export function build(groups, previous, version, allowDecrease = []) {
  const counts={}, shards=[], files=new Map();
  const seen = new Set();
  for (const kind of KEYS) {
    const rows = groups[kind];
    if (!Array.isArray(rows)) throw Error('Missing group: '+kind);
    if (['static','videos','tags','performers'].includes(kind) && !rows.length) throw Error('Empty required group: '+kind);
    if (!allowDecrease.includes(kind) && previous?.counts?.[kind] > 0 && rows.length < previous.counts[kind]*0.8) throw Error('Unexpected count decrease: '+kind);
    counts[kind]=rows.length;
    for (const row of rows) {
      if (!row.url.startsWith(SITE+'/') || seen.has(row.url)) throw Error('Invalid/duplicate URL: '+kind);
      seen.add(row.url);
    }
    for (let i=0;i<rows.length;i+=SHARD) {
      const name=kind+'-'+String(i/SHARD+1).padStart(3,'0')+'.xml';
      const slice=rows.slice(i,i+SHARD), body=urlset(slice);
      if (Buffer.byteLength(body)>50*1024*1024) throw Error('XML too large');
      shards.push({kind,name,count:slice.length});
      files.set(name,body);
    }
  }
  return {manifest:{version,generatedAt:new Date().toISOString(),counts,shards},files};
}
export async function publish(store, snapshot) {
  for (const [name,body] of snapshot.files) {
    checked(await store.upload(snapshot.manifest.version+'/'+name,body,{contentType:'application/xml',cacheControl:'86400',upsert:false}), 'upload '+name);
  }
  // The pointer is the only mutable object, written after all shards succeed.
  checked(await store.upload('current.json',JSON.stringify(snapshot.manifest),{contentType:'application/json',cacheControl:'0',upsert:true}),'publish manifest');
}
async function prune(store, keep) {
  let offset=0, folders=[];
  for (;;) {
    const result=checked(await store.list('',{limit:100,offset,sortBy:{column:'name',order:'asc'}}),'list snapshots');
    folders.push(...result);
    if (result.length<100) break;
    offset+=result.length;
  }
  for (const folder of folders) {
    const name=folder.name;
    if (!/^\d{13}-[0-9a-f-]{36}$/.test(name) || keep.has(name) || Date.now()-Number(name.slice(0,13))<7*86400000) continue;
    // Version folders contain only XML shard files and never other bucket objects.
    const objects=checked(await store.list(name,{limit:1000}),'list old snapshot');
    if(objects.length>=1000) throw Error('Unexpected snapshot size');
    const paths=objects.filter(o=>/^(static|videos|tags|performers|lists|profiles|makers|series|combos)-\d{3,}\.xml$/.test(o.name)).map(o=>name+'/'+o.name);
    if(paths.length) checked(await store.remove(paths),'prune old snapshot');
  }
}
async function main() {
  const { createClient }=await import('@supabase/supabase-js');
  const url=process.env.SUPABASE_URL||process.env.NEXT_PUBLIC_SUPABASE_URL;
  const key=process.env.SUPABASE_SERVICE_ROLE_KEY;
  if (!url||!key) throw Error('Missing server credentials');
  const client=createClient(url,key,{auth:{persistSession:false,autoRefreshToken:false}});
  const buckets=checked(await client.storage.listBuckets(),'list buckets');
  const bucket=buckets.find(b=>b.id===BUCKET);
  if (!bucket) checked(await client.storage.createBucket(BUCKET,{public:false}),'create private bucket');
  else if (bucket.public) throw Error('Sitemap bucket must be private');
  const store=client.storage.from(BUCKET);
  const prior=await store.download('current.json');
  let previous;
  if (prior.error) {
    // Distinguish an empty new bucket from a transient download failure.
    const entries=checked(await store.list('',{search:'current.json'}),'check manifest');
    if(entries.some(x=>x.name==='current.json')) throw Error('Cannot read previous manifest');
  } else previous=JSON.parse(await prior.data.text());
  if (previous && process.env.SITEMAP_SEED_ONLY==='true') { console.log('Existing sitemap snapshot: '+previous.version); return; }
  const groups=await collect(client);
  // 意図して件数を減らしたときだけ、手動実行で種類を指定する
  const allowDecrease=(process.env.SITEMAP_ALLOW_DECREASE??'').split(',').map(s=>s.trim()).filter(Boolean);
  const snapshot=build(groups,previous,Date.now()+'-'+randomUUID(),allowDecrease);
  await publish(store,snapshot);
  // 公開確認が、今回生成した版を検査できるように残す
  if (process.env.SITEMAP_VERSION_FILE) await writeFile(process.env.SITEMAP_VERSION_FILE,snapshot.manifest.version);
  console.log(JSON.stringify({event:'sitemap_published',...snapshot.manifest,shards:snapshot.manifest.shards.length}));
  try { await prune(store,new Set([snapshot.manifest.version,previous?.version])); } catch(e) { console.warn('Sitemap retention cleanup failed',e.message); }
}
if (process.argv[1] && import.meta.url===pathToFileURL(process.argv[1]).href) main().catch(e=>{console.error('Sitemap generation failed:',e.message);process.exitCode=1;});
