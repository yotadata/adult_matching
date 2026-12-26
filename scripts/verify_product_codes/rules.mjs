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

/** DVD 通販の商品 ID を、英字と番号に分ける。tk（特典版）と数字などの接頭辞は除く */
export function dvdKey(cid) {
  const m = /^(?:[hn]_\d+|\d+)?(?:tk)?([a-z]+?)0*(\d+)(?:tk|so|dod)?$/.exec(cid);
  return m && `${m[1].toUpperCase()}-${m[2].padStart(3, '0')}`;
}

export const normalizeTitle = (t) =>
  t.normalize('NFKC').replace(/【[^】]*】|（(?:ブルーレイディスク|DOD|BOD)）|\((?:ブルーレイディスク|DOD|BOD)\)/g, '').replace(/[\s!！?？・、。…]/g, '').toLowerCase();
