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
export function planDays({ start = START, end, completed = [], maxDays = 7 }) {
  if (!validDate(start) || !validDate(end) || start>end || !Number.isInteger(maxDays) || maxDays<1 || maxDays>14) throw new Error('Invalid planning range');
  const done = new Set(completed.map(x=>x.source+':'+x.release_date));
  const pending = day=>SOURCES.filter(source=>!done.has(source+':'+day)).map(source=>({source,day}));
  let dates = [];
  if(pending(end).length) dates.push(end);
  for (let day=start;day<=end && dates.length<maxDays;day=shift(day,1)) {
    if(day!==end && pending(day).length) dates.push(day);
  }
  return dates.flatMap(pending);
}
