// FANZA の external_id（配信 ID）から表示用の品番を作る規則。解釈できないものは null
export const RULES_VERSION = 'v1';

export function parseCid(cid) {
  const m = /^(h_\d+|\d+)?([a-z]+)(\d+)$/.exec(cid);
  if (!m) return null;
  const [, prefix = '', letters, digits] = m;
  return { prefix, letters, digits, number: digits.replace(/^0+(?=\d)/, '') };
}

/** 規則の単位: 情報源、接頭辞の形、数字部の桁の形 */
export function ruleKey(source, cid) {
  const p = parseCid(cid);
  if (!p) return null;
  const pre = p.prefix.startsWith('h_') ? 'h_' : p.prefix ? 'num' : 'none';
  const { digits: d } = p;
  const form = d.length !== 5 ? `${d.length}d` : d.startsWith('00') ? '5d-00' : d.startsWith('0') ? '5d-0' : '5d';
  return `${source}/${pre}/${form}`;
}

export function toCode(cid) {
  const p = parseCid(cid);
  return p && `${p.letters.toUpperCase()}-${p.number.padStart(3, '0')}`;
}

/** DVD 通販の商品 ID を、比べられる形にする。特典版（tk）、DOD・BOD 版、再発（re）などの印と接頭辞は除く */
export function dvdKeys(cid) {
  const m = /^(?:[hn]_\d+|\d+)?([a-z]+?)0*(\d+)(?:tk|so|re|r|dod|bod)*$/.exec(cid);
  if (!m) return [];
  const [, letters, number] = m;
  // 先頭の tk は特典版の印のことも、英字部の一部（TKBN など）のこともあるので、両方を候補にする
  const names = letters.startsWith('tk') && letters.length > 2 ? [letters, letters.slice(2)] : [letters];
  return names.map((l) => `${l.toUpperCase()}-${number.padStart(3, '0')}`);
}

export const normalizeTitle = (t) =>
  t.normalize('NFKC').replace(/【[^】]*】|（(?:ブルーレイディスク|DOD|BOD)）|\((?:ブルーレイディスク|DOD|BOD)\)/g, '').replace(/[\s!！?？・、。…]/g, '').toLowerCase();
