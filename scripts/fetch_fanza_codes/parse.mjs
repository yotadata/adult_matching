// FANZA の作品ページの HTML と robots.txt を読む（通信はしない）

const textLines = (html) => html
  .replace(/<(script|style|noscript)\b[\s\S]*?<\/\1>/gi, ' ')
  .replace(/<[^>]+>/g, '\n')
  .replace(/&nbsp;/g, ' ')
  .split('\n').map((s) => s.trim()).filter(Boolean)
  .join('\n');

const field = (text, label) => {
  const m = new RegExp(`${label}[：:]?[ \\t\\u3000]*\\n?[：:]?\\n?[ \\t\\u3000]*([0-9A-Za-z][0-9A-Za-z_-]*)(?=\\n|$)`).exec(text);
  return m ? m[1] : null;
};

/** 画面に出る文字から 2 つの欄を取り出す。欄がなければ null */
export function parsePage(html) {
  const text = textLines(html);
  return {
    deliveryCode: field(text, '配信品番'),
    makerCode: field(text, 'メーカー品番'),
    hasLabel: text.includes('メーカー品番'),
    labelOnlyInScript: !text.includes('メーカー品番') && html.includes('メーカー品番'),
    title: (/<title>([^<]*)<\/title>/i.exec(html)?.[1] ?? '').trim().slice(0, 80),
  };
}

/** robots.txt の「User-agent: *」で path が断られていれば true */
export function disallowed(robots, path) {
  let agents = [], inRules = false;
  const rules = [];
  for (const line of robots.split('\n')) {
    const m = /^\s*([A-Za-z-]+)\s*:\s*(.*?)\s*$/.exec(line.replace(/#.*/, ''));
    if (!m) continue;
    const [key, value] = [m[1].toLowerCase(), m[2]];
    if (key === 'user-agent') {
      if (inRules) { agents = []; inRules = false; }
      agents.push(value);
    } else if (key === 'disallow' || key === 'allow') {
      inRules = true;
      if (agents.includes('*') && value) rules.push({ allow: key === 'allow', value });
    }
  }
  const match = ({ value }) => new RegExp('^' + value.replace(/[.+?^{}()|[\]\\]/g, '\\$&').replace(/\*/g, '.*').replace(/\$$/, '$')).test(path);
  // 長い指定を優先する（同じ長さなら Allow）
  const hit = rules.filter(match).sort((a, b) => b.value.length - a.value.length || b.allow - a.allow)[0];
  return Boolean(hit) && !hit.allow;
}
