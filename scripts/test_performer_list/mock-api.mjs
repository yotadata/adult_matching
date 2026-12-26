import { createServer } from 'node:http';
const actress = [
  ['1', 'あっとゆう'], ['2', 'よしたかねね'], ['3', 'あいだあすか'], ['4', 'かわきたさいか'], ['5', 'じゅりあ'], ['9', 'がっきー'], ['10', 'わたなべまお'],
  ...Array.from({ length: 70 }, (_, i) => [String(101 + i), 'さとう']),
  ['999', 'みとうろく'], ['8', ''],
].map(([id, ruby]) => ({ id: Number(id), ruby }));
createServer((req, res) => {
  const q = new URL(req.url, 'http://x').searchParams;
  const offset = Number(q.get('offset')) - 1;
  res.end(JSON.stringify({ result: { total_count: actress.length, actress: actress.slice(offset, offset + Number(q.get('hits'))) } }));
}).listen(4000);
