// 作品（JSON 1 行 = {id, external_id, title}、標準入力）のうち DVD 一覧で確認できたものを、
// video_product_codes の COPY 形式（タブ区切り）で出す。使い方: node export.mjs <DVD 一覧の場所>
import { createInterface } from 'node:readline';
import { loadDvdIndex } from '../verify_product_codes/dvd_index.mjs';
import { RULES_VERSION, normalizeTitle, ruleKey, toCode } from '../verify_product_codes/rules.mjs';

const dvd = loadDvdIndex(process.argv[2]);
for await (const line of createInterface({ input: process.stdin })) {
  if (!line.startsWith('{')) continue;
  const { id, external_id, title } = JSON.parse(line);
  const code = toCode(external_id ?? '');
  const contentId = code && dvd.get(normalizeTitle(title))?.get(code);
  if (contentId) console.log([id, code, external_id, ruleKey('FANZA', external_id), RULES_VERSION, contentId].join('\t'));
}
