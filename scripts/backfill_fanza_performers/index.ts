// 指定した女優の作品を FANZA API から取り、取り込んだ場合に増えるものを表示する（書き込みなし）。
// 書き込みの処理は読み込まず、DB には anon キーで select だけを行う。
import fs from 'fs';
import axios from 'axios';
import ws from 'ws';
import { createClient } from '@supabase/supabase-js';
import { mapFanzaItem } from '../data_quality/fanza-item.ts';
import type { PreparedVideo } from '../data_quality/catalog-write.ts';
import { buildPlan } from './plan.ts';

const DIR = 'scripts/backfill_fanza_performers';
const HITS = 100;
// 取り込み(scripts/ingest_fanza)と同じフロア
const FLOORS = [
  { floor: 'videoa', source: 'FANZA' },
  { floor: 'videoc', source: 'FANZA_AMATEUR' },
];

function required(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`${name} が未設定`);
  return value;
}

async function fetchVideos(actressId: string): Promise<PreparedVideo[]> {
  const videos: PreparedVideo[] = [];
  for (const { floor, source } of FLOORS) {
    for (let offset = 1; ; offset += HITS) {
      await new Promise((r) => setTimeout(r, 1000));
      // エラーの詳細は URL に API キーを含むので出さない
      const response = await axios.get('https://api.dmm.com/affiliate/v3/ItemList', {
        timeout: 30000,
        params: {
          api_id: required('FANZA_API_ID'), affiliate_id: required('FANZA_API_AFFILIATE_ID'),
          site: 'FANZA', service: 'digital', floor, article: 'actress', article_id: actressId,
          hits: HITS, offset, output: 'json',
        },
      }).catch(() => { throw new Error(`FANZA API の取得に失敗 (actress=${actressId}, floor=${floor})`); });
      const result = response.data?.result;
      const total = Number(result?.total_count);
      if (!Number.isSafeInteger(total)) throw new Error(`FANZA API の応答が不正 (actress=${actressId})`);
      const items = result.items ?? [];
      if (!items.length && offset <= total) throw new Error(`FANZA API の応答が途中で切れた (actress=${actressId})`);
      for (const item of items) {
        const mapped = mapFanzaItem(item, source);
        if (mapped) videos.push(mapped);
      }
      if (offset + HITS > total) break;
    }
  }
  return videos;
}

async function main() {
  const db = createClient(required('NEXT_PUBLIC_SUPABASE_URL'), required('NEXT_PUBLIC_SUPABASE_ANON_KEY'), {
    auth: { persistSession: false },
    realtime: { transport: ws as any },
  });
  const existingValues = async (table: string, column: string, values: string[]) => {
    const found = new Set<string>();
    for (let i = 0; i < values.length; i += HITS) {
      const { data, error } = await db.from(table).select(column).in(column, values.slice(i, i + HITS));
      if (error) throw new Error(`${table} の読み取りに失敗 (${error.code})`);
      for (const row of data as any[]) found.add(String(row[column]));
    }
    return found;
  };

  const targets = fs.readFileSync(`${DIR}/targets.txt`, 'utf-8').split(/\r?\n/).filter((l) => /^\d+$/.test(l));
  const videos: PreparedVideo[] = [];
  for (const [i, id] of targets.entries()) {
    videos.push(...await fetchVideos(id));
    if ((i + 1) % 10 === 0) console.log(`取得 ${i + 1}/${targets.length}`);
  }

  const castIds = videos.flatMap((v) => v.performers.map((p) => (typeof p === 'string' ? '' : String(p.id ?? '')))).filter(Boolean);
  const { insert, summary } = buildPlan(targets, videos, {
    videoIds: await existingValues('videos', 'external_id', [...new Set(videos.map((v) => v.values.external_id))]),
    fanzaActressIds: await existingValues('performers', 'fanza_actress_id', [...new Set(castIds)]),
    tagNames: await existingValues('tags', 'name', [...new Set(videos.flatMap((v) => v.genres))]),
  });

  fs.mkdirSync(`${DIR}/.tmp`, { recursive: true });
  fs.writeFileSync(`${DIR}/.tmp/plan.json`, JSON.stringify({ summary, insert }, null, 2));
  console.log(JSON.stringify(summary, null, 2));
  console.log(`[dry-run] DB には書き込んでいない。内訳: ${DIR}/.tmp/plan.json`);
}

main().catch((error) => {
  console.error(error instanceof Error ? error.message : 'failed');
  process.exitCode = 1;
});
