// MGS の出演欄は「大学生」「20歳」やあだ名が多いため、FANZA の女優 ID がある女優と
// 一致する名前だけを紐づける。新しい出演者は登録しない。

export type Actress = { id: string; name: string };
export type ActressIndex = { full: Map<string, string | null>; alias: Map<string, string | null> };

const normalize = (value: string) => value.normalize('NFKC').replace(/\s+/g, '');

// 「芽衣奈（南芽衣奈）」は本名と括弧内の別名のどれでも引けるようにする
function aliases(name: string): string[] {
  return name.normalize('NFKC').split(/[()、,]+/).map(normalize).filter(Boolean);
}

// 同じキーに複数の女優がいる場合は null（どちらか分からないので紐づけない）
function add(map: Map<string, string | null>, key: string, id: string) {
  const current = map.get(key);
  map.set(key, current === undefined || current === id ? id : null);
}

export function buildActressIndex(actresses: Actress[]): ActressIndex {
  const index: ActressIndex = { full: new Map(), alias: new Map() };
  for (const { id, name } of actresses) {
    add(index.full, normalize(name), id);
    for (const key of aliases(name)) add(index.alias, key, id);
  }
  return index;
}

export function matchPerformerIds(names: string[], index: ActressIndex): string[] {
  // 年齢が書かれた出演欄は素人の紹介文。分割された下の名前が同名の女優に当たらないようにする
  if (names.some((name) => /([0-9]+|[?]+)\s*歳/.test(name.normalize('NFKC')))) return [];
  const ids = new Set<string>();
  for (const name of names) {
    const key = normalize(name);
    // 「りん」「ねね」のような短いかなはあだ名のことが多く、別人の女優と区別できない
    if (/^[ぁ-ゖァ-ヺー]{1,3}$/.test(key)) continue;
    const id = index.full.has(key) ? index.full.get(key) : index.alias.get(key);
    if (id) ids.add(id);
  }
  return [...ids];
}
