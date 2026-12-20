import { test } from 'node:test';
import assert from 'node:assert/strict';
import { mkdtempSync, mkdirSync, writeFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawnSync } from 'node:child_process';

test('runner precreates private writable journal and records terminal counts', () => {
  const dir=mkdtempSync(join(tmpdir(),'ingest-journal-'));
  try {
    const bin=join(dir,'bin'); mkdirSync(bin);
    writeFileSync(join(bin,'psql'), '#!/bin/sh\ncat >/dev/null\nprintf "[]\\n"\n', {mode:0o700});
    writeFileSync(join(bin,'docker'), `#!/bin/sh
[ "$1" = rm ] && exit 0
for arg in "$@"; do
 case "$arg" in
 INGEST_AUDIT_PATH=*) journal=\${arg#*=} ;;
 FLOOR=videoa) source=FANZA ;;
 FLOOR=videoc) source=FANZA_AMATEUR ;;
 esac
done
[ "$(stat -c '%a' "$journal")" = 600 ] || exit 42
[ "$(stat -c '%u' "$journal")" = "$(id -u)" ] || exit 42
printf '{"source":"%s","mode":"ingest","status":"success","counts":{"fetched":2,"success":2,"failure":0}}\\n' "$source" >> "$journal"
`,{mode:0o700});
    const script=fileURLToPath(new URL('./run-fanza-days.mjs',import.meta.url));
    const run=spawnSync(process.execPath,[script],{cwd:dir,encoding:'utf8',env:{...process.env,PATH:bin+':'+process.env.PATH,REMOTE_DATABASE_URL:'mock',INGEST_END_DATE:'2026-09-07',INGEST_MAX_DAYS:'1'}});
    assert.equal(run.status,0,run.stderr+run.stdout);
    const rows=run.stdout.trim().split('\n').map(JSON.parse);
    assert.equal(rows.length,3);
    for(const row of rows.slice(1)) {
      assert.equal(row.status,'success');
      assert.equal(row.journalState,'terminal_counts');
      assert.equal(row.containerExit,0);
      assert.equal(row.counts.fetched,2);
    }
  } finally { rmSync(dir,{recursive:true,force:true}); }
});
