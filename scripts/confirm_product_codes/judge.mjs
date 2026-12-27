// WILL グループのメーカー公式サイトの作品ページを読み、候補の品番と同じ作品・同じ品番かを判定する
import { normalizeTitle } from '../verify_product_codes/rules.mjs';

// videos.maker → 公式サイト。対象を増やすときは、利用規約と robots.txt を先に確認する
export const SITES = {
  'エスワン ナンバーワンスタイル': 's1s1s1.com',
  'ムーディーズ': 'moodyz.com',
  'マドンナ': 'madonna-av.com',
  'アタッカーズ': 'attackers.net',
  'アイデアポケット': 'ideapocket.com',
  'プレミアム': 'premium-beauty.com',
  'kawaii': 'kawaiikawaii.jp',
  'E-BODY': 'av-e-body.com',
  'Fitch': 'fitch-av.com',
  'kira☆kira': 'kirakira-av.com',
  '本中': 'honnaka.jp',
  'ワンズファクトリー': 'wanz-factory.com',
  'OPPAI': 'oppai-av.com',
  'ダスッ！': 'dasdas.jp',
};

const compact = (code) => code.replace(/-/g, '').toUpperCase();

export const pageUrl = (maker, code) => SITES[maker] && `https://${SITES[maker]}/works/detail/${compact(code)}`;

const decode = (s) => s.replace(/&(#x[0-9a-f]+|#\d+|amp|lt|gt|quot|apos);/gi, (m, e) => {
  if (e[0] !== '#') return { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'" }[e.toLowerCase()];
  return String.fromCodePoint(e[1].toLowerCase() === 'x' ? parseInt(e.slice(2), 16) : Number(e.slice(1)));
});
const text = (s) => decode(s.replace(/<[^>]+>/g, '')).trim();

/** 作品ページから、題名、品番の欄、配信版の購入リンクの ID を取り出す。404 は {notFound}、読めない形は null */
export function parsePage(html) {
  if (/<title>\s*404\s*\|/.test(html)) return { notFound: true };
  const start = html.indexOf('p-workPage l-wrap');
  if (start < 0) return null;
  // おすすめ作品の欄は読まない
  const end = html.indexOf('</section>', start);
  const main = html.slice(start, end < 0 ? undefined : end);

  const title = /<h2 class="p-workPage__title">([\s\S]*?)<\/h2>/.exec(main);
  const block = /<div class="th">\s*品番\s*<\/div>([\s\S]*?)(?=<div class="th">|$)/.exec(main);
  if (!title || !block) return null;
  const codes = [...block[1].matchAll(/<p>\s*(?:<span[^>]*>([^<]*)<\/span>)?([^<]*)<\/p>/g)]
    .map(([, media = '', code]) => ({ media: media.trim(), code: text(code) }));
  const cids = [...main.matchAll(/dmm\.co\.jp\/digital\/[a-z]+\/-\/detail\/=\/cid=([a-z0-9_]+)/g),
    ...main.matchAll(/video\.dmm\.co\.jp\/[a-z]+\/content\/\?id=([a-z0-9_]+)/g)].map((m) => m[1]);
  return { title: text(title[1]), codes, digitalCids: [...new Set(cids)] };
}

/**
 * 一致の条件は、DVD の品番が候補と同じで、かつ同じ作品と言えること。
 * 同じ作品: 配信版の購入リンクの ID が変換元の配信 ID と同じ。リンクがないページは、題名の一致で代える。
 */
export function judge(target, page) {
  if (page.notFound) return 'not_found';
  const dvd = page.codes.filter((c) => c.media === 'DVD');
  if (!dvd.length) return 'no_dvd_code';
  if (dvd.some((c) => compact(c.code) !== compact(target.code))) return 'code_mismatch';
  if (page.digitalCids.length) {
    return page.digitalCids.includes(target.external_id) ? 'confirmed_cid' : 'cid_mismatch';
  }
  return normalizeTitle(page.title) === normalizeTitle(target.title) ? 'confirmed_title' : 'title_mismatch';
}
