// 保存した DVD 一覧を「正規化した題名 → (品番 → 商品 ID)」にする
import { readFileSync, readdirSync } from 'node:fs';
import { dvdKeys, normalizeTitle } from './rules.mjs';

export function loadDvdIndex(dir) {
  const index = new Map();
  for (const f of readdirSync(dir).filter((f) => f.endsWith('.ndjson')).sort()) {
    for (const line of readFileSync(`${dir}/${f}`, 'utf8').split('\n').filter(Boolean)) {
      const [id, title] = JSON.parse(line);
      const key = normalizeTitle(title);
      if (!index.has(key)) index.set(key, new Map());
      const codes = index.get(key);
      // 同じ品番の版違いは、ID が小さい方を根拠に残す
      for (const code of dvdKeys(id)) if (!codes.has(code) || id < codes.get(code)) codes.set(code, id);
    }
  }
  return index;
}
