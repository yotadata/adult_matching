// 成果CSVを日次集計に取り込む。input/*.csv → output/*.csv
// 列構成が想定と違う場合は、何も書き出さずに終了する。
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const SUMMARY_COLUMNS = [
  'provider', 'date', 'reward_type', 'clicks', 'conversions', 'sales_amount_jpy', 'reward_jpy',
  'reward_status', 'timezone', 'source_file', 'imported_at',
];
export const CONVERSION_COLUMNS = [
  'provider', 'period_start', 'period_end', 'occurred_at', 'item_id', 'title', 'reward_type',
  'conversions', 'sales_amount_jpy', 'reward_jpy', 'reward_status', 'source_file', 'imported_at',
];
const RUN_COLUMNS = ['run_at', 'source_file', 'sha256', 'provider', 'rows', 'added', 'updated', 'unchanged'];
const VALUE_KEYS = ['clicks', 'conversions', 'sales_amount_jpy', 'reward_jpy'];

// 対応しているレポート形式。ヘッダーの完全一致で判定する。
// 空文字の項目は、そのレポートに値がないことを表す
const daily = (provider, rewardType, header, pick) => ({ kind: 'daily', provider, rewardType, header, pick });
const DMM_DAILY = ['日付', '報酬件数', '販売金額', '報酬額'];
const dmmDaily = (c) => ({ date: c[0], clicks: '', conversions: c[1], sales_amount_jpy: c[2], reward_jpy: c[3] });
const FORMATS = [
  daily('mgs', 'all', ['年月日', 'クリック数', '報酬件数', '販売金額', '獲得報酬', '振込予定日'],
    (c) => ({ date: c[0], clicks: c[1], conversions: c[2], sales_amount_jpy: c[3], reward_jpy: c[4] })),
  // ダイレクトとカテゴリは列が同じなので、ファイル名で区別する
  { ...daily('dmm', 'direct', DMM_DAILY, dmmDaily), namePrefix: 'dmm_reward-direct_' },
  { ...daily('dmm', 'category', DMM_DAILY, dmmDaily), namePrefix: 'dmm_reward-category_' },
  daily('dmm', 'service', ['日付', 'サービス新規獲得件数', 'サービス新規報酬額'],
    (c) => ({ date: c[0], clicks: '', conversions: c[1], sales_amount_jpy: '', reward_jpy: c[2] })),
  {
    kind: 'product',
    provider: 'dmm',
    header: ['サービス', '品番', '商品タイトル', '販売金額', '報酬体系', '報酬件数', '報酬額'],
    pick: (c, at) => {
      const rewardType = { ダイレクト: 'direct', カテゴリ: 'category' }[c[4]];
      if (!rewardType) throw new Error(`${at}: 未知の報酬体系です: ${c[4]}`);
      return {
        occurred_at: '', item_id: c[1], title: c[2], reward_type: rewardType,
        conversions: c[5], sales_amount_jpy: c[3], reward_jpy: c[6],
      };
    },
  },
  {
    kind: 'product',
    provider: 'mgs',
    header: ['購入日時', 'サイト', '品番', '商品名', '販売金額', '獲得報酬', '振込予定日'],
    pick: (c, at) => {
      const m = c[0].match(/^(\d{4})年(\d{2})月(\d{2})日 (\d{2}:\d{2})$/);
      if (!m) throw new Error(`${at}: 購入日時が不正です: ${c[0]}`);
      return {
        occurred_at: `${m[1]}-${m[2]}-${m[3]}T${m[4]}`, item_id: c[2], title: c[3], reward_type: 'all',
        conversions: '1', sales_amount_jpy: c[4], reward_jpy: c[5],
      };
    },
  },
];

// 引用符付きのCSVを解析する
export function parseCsv(text) {
  const rows = [];
  let row = [];
  let cell = '';
  let quoted = false;
  const src = text.replace(/^\uFEFF/, '');
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (quoted) {
      if (ch !== '"') cell += ch;
      else if (src[i + 1] === '"') { cell += '"'; i++; }
      else quoted = false;
    } else if (ch === '"') quoted = true;
    else if (ch === ',') { row.push(cell); cell = ''; }
    else if (ch === '\n') { row.push(cell); rows.push(row); row = []; cell = ''; }
    else if (ch !== '\r') cell += ch;
  }
  if (cell !== '' || row.length) { row.push(cell); rows.push(row); }
  return rows.filter((r) => r.some((c) => c !== ''));
}

export function toCsv(columns, rows) {
  const esc = (v) => (/[",\r\n]/.test(String(v)) ? `"${String(v).replace(/"/g, '""')}"` : String(v));
  return [columns, ...rows.map((r) => columns.map((k) => r[k]))].map((r) => r.map(esc).join(',')).join('\n') + '\n';
}

// UTF-8 として読めなければ Shift_JIS とみなす
function decode(buffer) {
  try {
    return new TextDecoder('utf-8', { fatal: true }).decode(buffer);
  } catch {
    return new TextDecoder('shift_jis', { fatal: true }).decode(buffer);
  }
}

function isDate(value) {
  const day = new Date(`${value}T00:00:00Z`);
  return /^\d{4}-\d{2}-\d{2}$/.test(value) && !Number.isNaN(day.getTime()) && day.toISOString().slice(0, 10) === value;
}

// ファイル名の <開始日>-<終了日> を読む
function periodOf(name) {
  const m = name.match(/_(\d{4})(\d{2})(\d{2})-(\d{4})(\d{2})(\d{2})\.csv$/i);
  const start = m && `${m[1]}-${m[2]}-${m[3]}`;
  const end = m && `${m[4]}-${m[5]}-${m[6]}`;
  if (!m || !isDate(start) || !isDate(end) || start > end) {
    throw new Error(`${name}: ファイル名に期間がありません（例: dmm_product_20261201-20261225.csv）`);
  }
  return { start, end };
}

export function parseReport(text, name) {
  const [header, ...body] = parseCsv(text);
  const matched = FORMATS.filter((f) => JSON.stringify(f.header) === JSON.stringify(header));
  if (!matched.length) throw new Error(`${name}: 未対応の列構成です: ${JSON.stringify(header ?? [])}`);
  const format = matched.find((f) => !f.namePrefix || name.startsWith(f.namePrefix));
  if (!format) throw new Error(`${name}: ファイル名を ${matched.map((f) => f.namePrefix).join(' か ')} で始めてください`);

  const period = format.kind === 'product' ? periodOf(name) : null;
  const seen = new Set();
  const rows = body.map((cells, i) => {
    const at = `${name} ${i + 2}行目`;
    if (cells.length !== header.length) throw new Error(`${at}: 列数が違います`);
    const row = format.pick(cells, at);
    for (const key of VALUE_KEYS) {
      if (row[key] === undefined || row[key] === '') continue;
      if (!/^\d+$/.test(row[key])) throw new Error(`${at}: ${key} が整数ではありません: ${row[key]}`);
      row[key] = Number(row[key]);
    }
    if (format.kind === 'daily') {
      if (!isDate(row.date)) throw new Error(`${at}: 日付が不正です: ${row.date}`);
      if (seen.has(row.date)) throw new Error(`${at}: 日付が重複しています: ${row.date}`);
      seen.add(row.date);
    } else if (row.occurred_at) {
      const day = row.occurred_at.slice(0, 10);
      if (day < period.start || day > period.end) throw new Error(`${at}: ファイル名の期間外の行です`);
    }
    return row;
  });
  // 成果がない期間の商品別レポートは、行が空でもよい
  if (!rows.length && format.kind === 'daily') throw new Error(`${name}: データ行がありません`);
  return { kind: format.kind, provider: format.provider, rewardType: format.rewardType, period, rows };
}

const summaryKey = (r) => `${r.provider}|${r.date}|${r.reward_type}`;

// provider・date・reward_type をキーに上書きする。値が同じ行は変更しない
export function mergeDaily(summary, report, rows, sourceFile, now) {
  const byKey = new Map(summary.map((r) => [summaryKey(r), r]));
  const count = { added: 0, updated: 0, unchanged: 0 };
  for (const row of rows) {
    const next = { provider: report.provider, reward_type: report.rewardType, ...row };
    const old = byKey.get(summaryKey(next));
    if (old && VALUE_KEYS.every((k) => String(old[k]) === String(next[k]))) { count.unchanged++; continue; }
    count[old ? 'updated' : 'added']++;
    byKey.set(summaryKey(next), {
      ...next,
      reward_status: 'accrued', // 発生ベース。確定額ではない
      timezone: 'Asia/Tokyo',
      source_file: sourceFile,
      imported_at: now,
    });
  }
  const merged = [...byKey.values()].sort((a, b) => summaryKey(a).localeCompare(summaryKey(b)));
  return { summary: merged, count };
}

const identity = (r) => JSON.stringify(
  ['occurred_at', 'item_id', 'title', 'reward_type', 'conversions', 'sales_amount_jpy', 'reward_jpy'].map((k) => String(r[k])),
);

// 商品別は行に固有のIDがないので、ファイルの期間ごと入れ替える。
// 期間の一部だけが重なる場合は二重計上になりうるのでエラーにする
export function replaceProducts(conversions, report, sourceFile, now) {
  const { start, end } = report.period;
  const kept = [];
  const replaced = [];
  for (const row of conversions) {
    if (row.provider !== report.provider || row.period_end < start || row.period_start > end) kept.push(row);
    else if (row.period_start >= start && row.period_end <= end) replaced.push(row);
    else throw new Error(`${sourceFile}: 取り込み済みの期間（${row.period_start}〜${row.period_end}）と一部が重なっています`);
  }
  const count = { added: 0, updated: 0, unchanged: 0 };
  const rows = report.rows.map((row) => {
    // MGSは購入日、DMMはレポートの期間がその行の期間
    const day = row.occurred_at.slice(0, 10);
    const next = { provider: report.provider, period_start: day || start, period_end: day || end, ...row };
    const i = replaced.findIndex((r) => identity(r) === identity(next) && r.period_start === next.period_start && r.period_end === next.period_end);
    if (i >= 0) { count.unchanged++; return replaced.splice(i, 1)[0]; }
    count.added++;
    return { ...next, reward_status: 'accrued', source_file: sourceFile, imported_at: now };
  });
  const merged = [...kept, ...rows].sort((a, b) =>
    `${a.provider}|${a.period_start}|${identity(a)}`.localeCompare(`${b.provider}|${b.period_start}|${identity(b)}`));
  return { conversions: merged, count };
}

function readTable(path, columns) {
  if (!existsSync(path)) return [];
  const [header, ...body] = parseCsv(readFileSync(path, 'utf8'));
  if (JSON.stringify(header) !== JSON.stringify(columns)) throw new Error(`${path}: 出力ファイルの列構成が変わっています`);
  return body.map((r) => Object.fromEntries(columns.map((k, i) => [k, r[i]])));
}

function writeAtomic(path, content) {
  writeFileSync(`${path}.tmp`, content);
  renameSync(`${path}.tmp`, path);
}

export function run(inputDir, outputDir, now = new Date().toISOString()) {
  // 同じ日が複数ファイルにある場合は、更新日時が新しいファイルを優先する
  const files = readdirSync(inputDir)
    .filter((f) => f.toLowerCase().endsWith('.csv'))
    .map((f) => ({ name: f, mtime: statSync(join(inputDir, f)).mtimeMs }))
    .sort((a, b) => a.mtime - b.mtime || a.name.localeCompare(b.name));
  if (!files.length) throw new Error('input にCSVがありません');

  // すべて解析できてから書き出す
  const reports = files.map(({ name }) => {
    const buffer = readFileSync(join(inputDir, name));
    return { name, sha256: createHash('sha256').update(buffer).digest('hex'), ...parseReport(decode(buffer), name) };
  });

  mkdirSync(outputDir, { recursive: true });
  const summaryPath = join(outputDir, 'affiliate_daily_summary.csv');
  const conversionsPath = join(outputDir, 'affiliate_conversions.csv');
  const runsPath = join(outputDir, 'import_runs.csv');
  let summary = readTable(summaryPath, SUMMARY_COLUMNS);
  let conversions = readTable(conversionsPath, CONVERSION_COLUMNS);
  const runs = readTable(runsPath, RUN_COLUMNS);

  // 同じ実行内で同じ日が何度も出る場合は、最後の値だけを反映する
  const keyOf = (report, row) => summaryKey({ provider: report.provider, reward_type: report.rewardType, date: row.date });
  const latest = new Map();
  for (const report of reports.filter((r) => r.kind === 'daily')) {
    for (const row of report.rows) latest.set(keyOf(report, row), report.name);
  }
  // 商品別は期間の短いファイルから反映し、同じ期間なら新しいファイルが残る
  const days = (r) => (r.period ? Date.parse(r.period.end) - Date.parse(r.period.start) : 0);
  // 別の商品別CSVの期間に完全に含まれるCSVは、古い取得分として読み飛ばす
  const superseded = (a) => a.kind === 'product' && reports.some((b) => b !== a && b.kind === 'product'
    && b.provider === a.provider && b.period.start <= a.period.start && b.period.end >= a.period.end
    && days(b) > days(a));
  for (const report of [...reports].sort((a, b) => days(a) - days(b))) {
    let result;
    if (superseded(report)) {
      result = { count: { added: 0, updated: 0, unchanged: 0 } };
    } else if (report.kind === 'daily') {
      const rows = report.rows.filter((r) => latest.get(keyOf(report, r)) === report.name);
      result = mergeDaily(summary, report, rows, report.name, now);
      summary = result.summary;
    } else {
      result = replaceProducts(conversions, report, report.name, now);
      conversions = result.conversions;
    }
    runs.push({
      run_at: now, source_file: report.name, sha256: report.sha256,
      provider: report.provider, rows: report.rows.length, ...result.count,
    });
  }
  writeAtomic(summaryPath, toCsv(SUMMARY_COLUMNS, summary));
  writeAtomic(conversionsPath, toCsv(CONVERSION_COLUMNS, conversions));
  writeAtomic(runsPath, toCsv(RUN_COLUMNS, runs));
  return { summary, conversions, runs: runs.slice(-reports.length) };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const { summary, conversions, runs } = run(process.argv[2] ?? 'input', process.argv[3] ?? 'output');
    for (const r of runs) {
      console.log(`${r.source_file} (${r.provider}): ${r.rows}行 追加${r.added} 更新${r.updated} 変更なし${r.unchanged}`);
    }
    for (const provider of [...new Set(summary.map((r) => r.provider))]) {
      const rows = summary.filter((r) => r.provider === provider);
      const sum = (k) => rows.reduce((total, r) => total + Number(r[k]), 0);
      console.log(`[${provider}] 日別: クリック${rows.some((r) => r.clicks !== '') ? sum('clicks') : '不明'} 成果${sum('conversions')} 報酬${sum('reward_jpy')}円`);
      const items = conversions.filter((r) => r.provider === provider);
      const total = (k) => items.reduce((t, r) => t + Number(r[k]), 0);
      console.log(`[${provider}] 商品別: 成果${total('conversions')} 報酬${total('reward_jpy')}円`);
    }
  } catch (error) {
    console.error(`取り込み失敗: ${error.message}`);
    process.exit(1);
  }
}
