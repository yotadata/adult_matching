// SLO(暫定値)の判定。通知だけに使い、取り込みは止めない。
const RULES = {
  C1: (v) => v > 3,
  C2: (v, past) => past !== null && past - v >= 0.05, // 7 日以上前の値からの低下
  C3: (v) => v > 2,
  F1: (v) => v < 0.9,
  F2: (v) => v > 7,
  F3: (v) => v > 3,
  K1: (v) => v > 0,
  K2_price: (v) => v > 10,
  K2_images: (v) => v > 10,
  K2_sample: (v) => v > 10,
  K2_duration: (v) => v > 10,
  R1_flag: (v) => v > 0,
  R1_performer_order: (v) => v > 0,
  R1_tag_order: (v) => v > 0,
  R1_tag_totals: (v) => v > 0,
  E1: (v) => v < 0.9,
};

// breach: true=異常, false=正常, null=判断できない(開いている異常はそのまま残す)
export function evaluate(rows, baseline = []) {
  return rows.map((r) => {
    const past = baseline.find((b) => b.metric_id === r.metric_id && b.source === r.source);
    const breach = r.status === 'ok' ? RULES[r.metric_id](Number(r.value), past ? Number(past.value) : null) : null;
    return { metric_id: r.metric_id, source: r.source, value: r.value, breach };
  });
}

export function message({ opened, resolved }, link = '') {
  const line = (a) => `- ${a.metric_id} (${a.source})${a.opened_value === null ? '' : ` 検知時の値 ${a.opened_value}`}`;
  return [
    opened.length ? `データ品質の異常を検知\n${opened.map(line).join('\n')}` : '',
    resolved.length ? `復旧\n${resolved.map(line).join('\n')}` : '',
    link,
  ].filter(Boolean).join('\n').slice(0, 1900);
}
