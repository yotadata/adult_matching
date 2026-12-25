// 成果CSVを日次集計に取り込む。input/*.csv → output/*.csv
// 列構成が想定と違う場合は、何も書き出さずに終了する。
import { createHash } from 'node:crypto';
import { existsSync, mkdirSync, readdirSync, readFileSync, renameSync, statSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

export const SUMMARY_COLUMNS = [
  'provider', 'date', 'clicks', 'conversions', 'sales_amount_jpy', 'reward_jpy',
  'reward_status', 'timezone', 'source_file', 'imported_at',
];
const RUN_COLUMNS = ['run_at', 'source_file', 'sha256', 'provider', 'rows', 'added', 'updated', 'unchanged'];

// 対応しているレポート形式。ヘッダーの完全一致で判定する
const FORMATS = [
  {
    provider: 'mgs',
    header: ['年月日', 'クリック数', '報酬件数', '販売金額', '獲得報酬', '振込予定日'],
    toRow: (c) => ({
      date: c[0],
      clicks: c[1],
      conversions: c[2],
      sales_amount_jpy: c[3],
      reward_jpy: c[4],
    }),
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

export function parseReport(text, name) {
  const [header, ...body] = parseCsv(text);
  const format = FORMATS.find((f) => JSON.stringify(f.header) === JSON.stringify(header));
  if (!format) throw new Error(`${name}: 未対応の列構成です: ${JSON.stringify(header ?? [])}`);

  const seen = new Set();
  const rows = body.map((cells, i) => {
    const at = `${name} ${i + 2}行目`;
    if (cells.length !== header.length) throw new Error(`${at}: 列数が違います`);
    const row = format.toRow(cells);
    const day = new Date(`${row.date}T00:00:00Z`);
    if (!/^\d{4}-\d{2}-\d{2}$/.test(row.date) || Number.isNaN(day.getTime()) || day.toISOString().slice(0, 10) !== row.date) {
      throw new Error(`${at}: 日付が不正です: ${row.date}`);
    }
    if (seen.has(row.date)) throw new Error(`${at}: 日付が重複しています: ${row.date}`);
    seen.add(row.date);
    for (const key of ['clicks', 'conversions', 'sales_amount_jpy', 'reward_jpy']) {
      if (!/^\d+$/.test(row[key])) throw new Error(`${at}: ${key} が整数ではありません: ${row[key]}`);
      row[key] = Number(row[key]);
    }
    return row;
  });
  if (!rows.length) throw new Error(`${name}: データ行がありません`);
  return { provider: format.provider, rows };
}

// provider と date をキーに上書きする。値が同じ行は変更しない
export function merge(summary, report, sourceFile, now) {
  const byKey = new Map(summary.map((r) => [`${r.provider}|${r.date}`, r]));
  const count = { added: 0, updated: 0, unchanged: 0 };
  for (const row of report.rows) {
    const key = `${report.provider}|${row.date}`;
    const old = byKey.get(key);
    const same = old && ['clicks', 'conversions', 'sales_amount_jpy', 'reward_jpy'].every((k) => Number(old[k]) === row[k]);
    if (same) { count.unchanged++; continue; }
    count[old ? 'updated' : 'added']++;
    byKey.set(key, {
      provider: report.provider,
      ...row,
      reward_status: 'accrued', // 発生ベース。確定額ではない
      timezone: 'Asia/Tokyo',
      source_file: sourceFile,
      imported_at: now,
    });
  }
  const merged = [...byKey.values()].sort((a, b) => a.date.localeCompare(b.date) || a.provider.localeCompare(b.provider));
  return { summary: merged, count };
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
  const runsPath = join(outputDir, 'import_runs.csv');
  const before = readTable(summaryPath, SUMMARY_COLUMNS);
  const runs = readTable(runsPath, RUN_COLUMNS);

  // 同じ実行内で同じ日が何度も出る場合は、最後の値だけを反映する
  const latest = new Map();
  for (const report of reports) {
    for (const row of report.rows) latest.set(`${report.provider}|${row.date}`, report.name);
  }
  let summary = before;
  for (const report of reports) {
    const rows = report.rows.filter((r) => latest.get(`${report.provider}|${r.date}`) === report.name);
    const result = merge(summary, { ...report, rows }, report.name, now);
    summary = result.summary;
    runs.push({
      run_at: now, source_file: report.name, sha256: report.sha256,
      provider: report.provider, rows: report.rows.length, ...result.count,
    });
  }
  writeAtomic(summaryPath, toCsv(SUMMARY_COLUMNS, summary));
  writeAtomic(runsPath, toCsv(RUN_COLUMNS, runs));
  return { summary, runs: runs.slice(-reports.length) };
}

if (import.meta.url === pathToFileURL(process.argv[1]).href) {
  try {
    const { summary, runs } = run(process.argv[2] ?? 'input', process.argv[3] ?? 'output');
    for (const r of runs) {
      console.log(`${r.source_file} (${r.provider}): ${r.rows}行 追加${r.added} 更新${r.updated} 変更なし${r.unchanged}`);
    }
    for (const provider of [...new Set(summary.map((r) => r.provider))]) {
      const rows = summary.filter((r) => r.provider === provider);
      const sum = (k) => rows.reduce((total, r) => total + Number(r[k]), 0);
      console.log(`[${provider}] ${rows[0].date}〜${rows.at(-1).date} クリック${sum('clicks')} 成果${sum('conversions')} 販売${sum('sales_amount_jpy')}円 報酬${sum('reward_jpy')}円`);
    }
  } catch (error) {
    console.error(`取り込み失敗: ${error.message}`);
    process.exit(1);
  }
}
