import { appendFileSync, mkdirSync } from 'node:fs';
import { dirname } from 'node:path';
import { randomUUID } from 'node:crypto';

export type RunCounts = { success: number; failure: number; fetched: number; skipped?: number; total?: number; incomplete?: boolean };
type RunAction = () => Promise<RunCounts>;

// Operational metadata only: no source payloads, identities, URLs, credentials or error bodies.
export async function auditRun(source: string, mode: 'ingest' | 'ranking', action: RunAction): Promise<RunCounts> {
  const runId = randomUUID();
  const startedAt = new Date().toISOString();
  const file = process.env.INGEST_AUDIT_PATH || 'scripts/data_quality/.tmp/ingestion-runs.jsonl';
  function record(event: Record<string, unknown>) {
    const row = JSON.stringify({ run_id: runId, source, mode, started_at: startedAt, ...event });
    mkdirSync(dirname(file), { recursive: true });
    appendFileSync(file, row + '\n', { mode: 0o600 });
    console.log('[ingestion_audit] ' + row);
  }
  // Fail before any ingestion if the operational journal cannot be initialized.
  record({ status: 'started' });
  let counts: RunCounts;
  try {
    counts = await action();
  } catch {
    record({ status: 'failed', finished_at: new Date().toISOString(), counts: null });
    throw new Error('Ingestion failed; inspect preceding operation logs.');
  }
  const failed = counts.failure > 0 || counts.incomplete === true;
  record({ status: failed ? 'failed' : 'success', finished_at: new Date().toISOString(), counts });
  if (failed) throw new Error('Ingestion incomplete or had failed records.');
  return counts;
}

// Use actual persisted relations, not the incoming metadata.
// When there are no relations, avoid writing a stale false over a concurrent additive import.
// Existing false positives are repaired by the explicit SQL repair; the monitor also detects deletes.
export async function syncLinkedFlag(db: any, videoId: string): Promise<boolean> {
  const { count, error } = await db.from('video_performers')
    .select('video_id', { count: 'exact', head: true }).eq('video_id', videoId);
  if (error || count === null || count === undefined) return false;
  if (count === 0) return true;
  const { error: updateError } = await db.from('videos').update({ has_performer: true }).eq('id', videoId);
  return !updateError;
}
