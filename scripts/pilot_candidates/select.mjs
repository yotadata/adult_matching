// 指標（metrics.csv）、設定（config.json）、掲載の確認記録（publication_review.csv）から順位と公開対象を決める。
// 時刻、乱数、ロケール、入力の行の順に依存しない。使い方: node select.mjs <実行ディレクトリ>
import { createHash } from 'node:crypto';
import { readFileSync, writeFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

const CRITERIA = ['c1_no_minor', 'c2_no_illegal', 'c3_real_name', 'c4_theme_allowed'];
const METRICS = ['impressions', 'recent_works', 'performers', 'sample_ratio'];

export function parseCsv(text) {
  const rows = [];
  let row = [], cell = '', quoted = false;
  const src = text.replace(/\r\n/g, '\n');
  for (let i = 0; i < src.length; i++) {
    const c = src[i];
    if (quoted) {
      if (c === '"' && src[i + 1] === '"') { cell += '"'; i++; }
      else if (c === '"') quoted = false;
      else cell += c;
    } else if (c === '"') quoted = true;
    else if (c === ',') { row.push(cell); cell = ''; }
    else if (c === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; }
    else cell += c;
  }
  if (cell !== '' || row.length) { row.push(cell); rows.push(row); }
  const [head, ...body] = rows.filter((r) => !(r.length === 1 && r[0] === '') && !r[0].startsWith('#'));
  return body.map((r) => Object.fromEntries(head.map((k, i) => [k, r[i] ?? ''])));
}

export function toCsv(cols, rows) {
  const cell = (v) => (/[",\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  return [cols, ...rows.map((r) => cols.map((c) => r[c]))].map((r) => r.map(cell).join(',')).join('\n') + '\n';
}

const id = (r) => [r.kind, r.key, r.maker_key].join('\u0000');
const cmp = (a, b) => (a < b ? -1 : a > b ? 1 : 0);
// 欠損（空欄や数値でない値）は null
const num = (v) => (/^\d+$/.test(v) ? Number(v) : null);

// 掲載の確認記録。不備がある行は黙って無視せず、止める
export function readReviews(rows, asOf) {
  const map = new Map();
  for (const r of rows) {
    const where = `${r.kind} ${r.key}`;
    if (map.has(id(r))) throw new Error(`確認記録が重複: ${where}`);
    if (!['approved', 'rejected'].includes(r.status)) throw new Error(`status が不正: ${where}`);
    if (!r.confirmed_by || !/^\d{4}-\d{2}-\d{2}$/.test(r.confirmed_at)) throw new Error(`確認者か確認日がない: ${where}`);
    if (r.status === 'approved' && CRITERIA.some((c) => r[c] !== 'ok')) throw new Error(`基準の確認が足りない: ${where}`);
    // 基準日より後の確認は、その基準日の結果に使わない
    if (r.confirmed_at <= asOf) map.set(id(r), r.status);
  }
  return map;
}

function reasons(r, e, generic) {
  const n = Object.fromEntries(['works', 'recent_works', 'impressions', 'performers', 'listable_works', 'sample_works', 'makers_with_name'].map((k) => [k, num(r[k])]));
  if (Object.values(n).includes(null)) return ['missing_value'];
  const out = [];
  if (n.works < e.min_works) out.push('works');
  if (n.recent_works < e.min_recent_works) out.push('recent_works');
  if (n.listable_works * 100 < n.works * e.min_listable_pct) out.push('listable');
  if (n.sample_works * 100 < n.works * e.min_sample_pct) out.push('sample');
  if ([...r.key].length < e.min_name_length) out.push('name_length');
  if (r.kind === 'series' && n.makers_with_name !== 1) out.push('shared_series_name');
  if (r.kind === 'series' && generic.test(r.key)) out.push('generic_name');
  return out;
}

export function select(metrics, config, reviews) {
  const generic = new RegExp(config.eligibility.series_generic_pattern, 'u');
  const weightKeys = Object.keys(config.weights).sort();
  if (weightKeys.join() !== [...METRICS].sort().join()) throw new Error('weights の項目が違う');
  if (METRICS.some((m) => !Number.isInteger(config.weights[m]) || config.weights[m] < 0)) throw new Error('weights は 0 以上の整数');
  if (new Set(metrics.map(id)).size !== metrics.length) throw new Error('指標の行が重複');

  const ranking = [], selected = [];
  for (const kind of Object.keys(config.limits).sort()) {
    const rows = metrics.filter((r) => r.kind === kind).map((r) => {
      const why = reasons(r, config.eligibility, generic);
      const works = num(r.works);
      return {
        ...r,
        sample_ratio: works ? Math.floor((num(r.sample_works) ?? 0) * 10000 / works) : 0,
        eligible: why.length ? 'no' : 'yes',
        ineligible_reasons: why.join(' '),
        publication: reviews.get(id(r)) ?? 'unreviewed',
      };
    });
    const eligible = rows.filter((r) => r.eligible === 'yes');
    // 各指標を、足切りを通った対象の中の順位（0〜10000 の整数）にする
    for (const m of METRICS) {
      const sorted = eligible.map((r) => Number(r[m])).sort((a, b) => a - b);
      const below = new Map();
      sorted.forEach((v, i) => { if (!below.has(v)) below.set(v, i); });
      for (const r of eligible) r[`points_${m}`] = Math.floor(below.get(Number(r[m])) * 10000 / Math.max(sorted.length - 1, 1));
    }
    for (const r of eligible) r.score = METRICS.reduce((s, m) => s + config.weights[m] * r[`points_${m}`], 0);
    eligible.sort((a, b) => b.score - a.score || Number(b.impressions) - Number(a.impressions)
      || Number(b.recent_works) - Number(a.recent_works) || Number(b.works) - Number(a.works)
      || cmp(a.key, b.key) || cmp(a.maker_key, b.maker_key));
    eligible.forEach((r, i) => { r.rank = i + 1; });
    const rest = rows.filter((r) => r.eligible === 'no').sort((a, b) => cmp(a.key, b.key) || cmp(a.maker_key, b.maker_key));
    ranking.push(...eligible, ...rest);
    selected.push(...eligible.filter((r) => r.publication === 'approved').slice(0, config.limits[kind]));
  }
  return { ranking, selected };
}

export const COLUMNS = ['kind', 'rank', 'score', 'publication', 'eligible', 'ineligible_reasons', 'name', 'maker_name', 'key', 'maker_key',
  'works', 'recent_works', 'impressions', 'impression_pages', 'performers', 'listable_works', 'sample_works', 'sample_ratio', 'makers_with_name',
  ...METRICS.map((m) => `points_${m}`)];

export function run(dir) {
  const read = (name) => readFileSync(`${dir}/${name}`, 'utf8');
  const meta = JSON.parse(read('meta.json'));
  const config = JSON.parse(read('config.json'));
  const reviews = readReviews(parseCsv(read('publication_review.csv')), meta.as_of);
  const { ranking, selected } = select(parseCsv(read('metrics.csv')), config, reviews);
  const fill = (rows) => rows.map((r) => Object.fromEntries(COLUMNS.map((c) => [c, r[c] ?? ''])));
  const outputs = { 'ranking.csv': toCsv(COLUMNS, fill(ranking)), 'selected.csv': toCsv(COLUMNS, fill(selected)) };
  const sha = (text) => createHash('sha256').update(text).digest('hex');
  outputs['manifest.json'] = JSON.stringify({
    as_of: meta.as_of,
    inputs: Object.fromEntries(['meta.json', 'config.json', 'publication_review.csv', 'metrics.csv', 'impressions.csv'].map((f) => [f, sha(read(f))])),
    outputs: { 'ranking.csv': sha(outputs['ranking.csv']), 'selected.csv': sha(outputs['selected.csv']) },
  }, null, 2) + '\n';
  return outputs;
}

if (import.meta.url === pathToFileURL(process.argv[1] ?? '').href) {
  const dir = process.argv[2];
  for (const [name, text] of Object.entries(run(dir))) writeFileSync(`${dir}/${name}`, text);
  for (const name of ['ranking.csv', 'selected.csv']) console.log(name, parseCsv(readFileSync(`${dir}/${name}`, 'utf8')).length);
}
