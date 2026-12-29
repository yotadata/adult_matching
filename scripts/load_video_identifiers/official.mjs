// 公式サイトの確認結果（results.jsonl）から、確認できた作品の番号を COPY 用の行にする
import { createInterface } from 'node:readline';

const clean = (s) => String(s ?? '').replace(/[\t\r\n\\]/g, ' ').trim();

for await (const line of createInterface({ input: process.stdin })) {
  if (!line.trim()) continue;
  const r = JSON.parse(line);
  if (!r.status.startsWith('confirmed_')) continue;
  for (const { media, code } of r.page_codes) {
    if (!clean(code)) continue;
    process.stdout.write([r.video_id, r.external_id, clean(media) || '\\N', clean(code), r.url, r.checked_at].map(String).join('\t') + '\n');
  }
}
