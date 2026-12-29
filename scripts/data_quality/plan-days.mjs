export const SOURCES = ['FANZA', 'FANZA_AMATEUR'];
export const START = '2026-09-07';
export function validDate(s) {
  return typeof s === 'string' && /^\d{4}-\d{2}-\d{2}$/.test(s) &&
    Number.isFinite(Date.parse(s)) && new Date(Date.parse(s)).toISOString().slice(0,10) === s;
}
export function shift(day, n) {
  if (!validDate(day)) throw new Error('Invalid date');
  return new Date(Date.parse(day) + n * 86400000).toISOString().slice(0,10);
}
export function jstYesterday(now = new Date()) {
  return shift(new Date(now.getTime()+9*3600000).toISOString().slice(0,10),-1);
}
// Latest closed day first, then oldest incomplete day; each source independently checkpointed.
// backlogDays reserves a separate budget for old days, so a pending new day cannot starve them.
// Days that failed before go after untried days, so one broken day cannot block the backlog
// (guarded runs stop at the first failure).
export function planDays({ start = START, end, completed = [], maxDays = 7, backlogDays, reconcileDays = 0, failures = [] }) {
  const count = (n, min) => Number.isInteger(n) && n >= min && n <= 14;
  if (!validDate(start) || !validDate(end) || start>end || !count(maxDays,1) || !count(reconcileDays,0) ||
      (backlogDays !== undefined && !count(backlogDays,0))) throw new Error('Invalid planning range');
  const done = new Set(completed.map(x=>x.source+':'+x.release_date));
  const pending = day=>SOURCES.filter(source=>!done.has(source+':'+day)).map(source=>({source,day}));
  const failed = day => failures.filter(x=>x.release_date===day).reduce((n,x)=>n+Number(x.count),0);
  const reserved = backlogDays !== undefined;
  // With a reserved budget, the last three days count as new releases.
  const freshFrom = reserved ? shift(end,-2) : end;
  const fresh = [], backlog = [];
  for (let day=end; day>=start && day>=freshFrom; day=shift(day,-1)) if(pending(day).length) fresh.push(day);
  for (let day=start; day<freshFrom && day<=end; day=shift(day,1)) if(pending(day).length) backlog.push(day);
  backlog.sort((a,b)=>failed(a)-failed(b) || a.localeCompare(b));
  const dates = reserved
    ? [...fresh.slice(0,maxDays), ...backlog.slice(0,backlogDays)]
    : [...fresh, ...backlog].slice(0,maxDays);
  return [...dates.flatMap(pending), ...planReconcile({ end, completed, reconcileDays, failures })];
}
// Re-read completed days: 7 and 30 days after release to pick up works added later,
// then days never checked against the source total (verified === false), oldest first.
// A day whose reconciliation failed once is retried first (works may be half written); after two
// failures it goes last, so it cannot block the others. Ingestion failures do not count.
function planReconcile({ end, completed, reconcileDays, failures }) {
  if (!reconcileDays) return [];
  const today = shift(end,1);
  const failed = day => failures.filter(x=>x.release_date===day).reduce((n,x)=>n+Number(x.reconcile_count??0),0);
  const aged = x => Boolean(x.last_success) && [7,30].some(age => {
    const at = shift(x.release_date, age);
    return at <= today && x.last_success.slice(0,10) < at;
  });
  const due = completed.filter(x => x.verified===false || aged(x));
  const retry = day => failed(day)===1 ? 0 : failed(day)===0 ? 1 : 2;
  const rank = day => due.some(x=>x.release_date===day && aged(x)) ? 0 : 1;
  const days = [...new Set(due.map(x=>x.release_date))]
    .sort((a,b)=>retry(a)-retry(b) || rank(a)-rank(b) || a.localeCompare(b))
    .slice(0,reconcileDays);
  return days.flatMap(day=>SOURCES.filter(source=>due.some(x=>x.source===source && x.release_date===day))
    .map(source=>({source,day,kind:'reconcile'})));
}
