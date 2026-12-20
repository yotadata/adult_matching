import { readFileSync } from 'node:fs';
import { pathToFileURL } from 'node:url';

export function evaluateReport(report, now = Date.now()) {
  if (!report || !Array.isArray(report.sources) || !Array.isArray(report.ranking) ||
      !Number.isFinite(Date.parse(report.observed_at))) throw new Error('Invalid report');
  const errors = [];
  const warnings = [];
  for (const name of ['FANZA', 'FANZA_AMATEUR', 'mgs']) {
    const row = report.sources.find((s) => s.source === name);
    if (!row || !Number.isInteger(row.total) || row.total <= 0 ||
      !Number.isInteger(row.mismatches) || row.mismatches < 0 || row.mismatches > row.total) {
      errors.push(name + ': missing or invalid data'); continue;
    }
    if (row.mismatches) errors.push(name + ': flag mismatches=' + row.mismatches);
    const date = Date.parse(row.last_created);
    if (!Number.isFinite(date) || now - date > 30 * 86400_000) warnings.push(name + ': no recent creations (not a last-ingest timestamp)');
  }
  for (const name of ['fanza_videoa', 'fanza_videoc']) {
    const row = report.ranking.find((r) => r.source === name);
    const date = Date.parse(row?.last_updated);
    if (!Number.isFinite(date) || now - date > 14 * 86400_000) warnings.push(name + ': stale or unknown ranking timestamp');
  }
  return { errors, warnings };
}
if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  const report = JSON.parse(readFileSync(process.argv[2], 'utf8'));
  const { errors, warnings } = evaluateReport(report);
  console.log(JSON.stringify(report, null, 2));
  for (const message of warnings) console.log('::warning::' + message);
  for (const message of errors) console.error('::error::' + message);
  if (errors.length) process.exitCode = 1;
}
