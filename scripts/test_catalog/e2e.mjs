// シリーズ一覧の絞り込みを実際の画面で確認する。e2e.sh から呼ぶ
import { chromium, devices } from 'playwright';

const browser = await chromium.launch();
const context = await browser.newContext(devices['iPhone SE']);
await context.route('**/*', (route) => {
  const url = new URL(route.request().url());
  return url.hostname === 'app' && url.pathname !== '/_next/image' ? route.continue() : route.abort();
});
const page = await context.newPage();
let failed = false;
const check = (label, ok) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}`);
  failed ||= !ok;
};
// 画面の操作が固まると、何時間も終わらないことがあった
setTimeout(() => {
  console.log('FAIL 5 分たっても終わらないので打ち切る');
  process.exit(1);
}, 300_000).unref();
const names = () => page.locator('section ul > li p:first-of-type').allInnerTexts();
// 絞り込みの全件は後から読み込むので、そろうまで少し待つ
const only = async (...expected) => {
  const want = JSON.stringify(expected.sort());
  for (let i = 0; i < 50; i++) {
    if (JSON.stringify((await names()).sort()) === want) return true;
    await page.waitForTimeout(100);
  }
  return false;
};
const search = page.getByRole('searchbox');
const genre = page.getByRole('button', { name: 'テストジャンル' });

// ページが分かれる件数のときは、絞り込みがページをまたぐことだけを確認する
if (process.env.PAGED) {
  await page.goto('http://app:3000/series', { waitUntil: 'networkidle' });
  const first = await names();
  check('1 ページ目は一部だけ', first.length > 0 && first.length < 450);
  await page.goto('http://app:3000/series?page=2', { waitUntil: 'networkidle' });
  const hidden = (await names()).find((n) => n.startsWith('量産') && !first.includes(n));
  await page.goto('http://app:3000/series', { waitUntil: 'networkidle' });
  await search.fill(hidden);
  await page.getByText(/\d+ シリーズ$/).waitFor({ timeout: 10000 }).catch(() => {});
  check('ほかのページのシリーズも検索できる', (await names()).includes(hidden));
  check('絞り込み中はページ送りを出さない', (await page.getByRole('navigation', { name: 'ページ送り' }).count()) === 0);
  await search.fill('');
  check('解除するとこのページに戻る', JSON.stringify(await names()) === JSON.stringify(first));
  // 絞り込んだ長い一覧の下の方から詳細へ行き、戻る
  await search.fill('量産');
  await page.getByText('450 シリーズ').waitFor({ timeout: 10000 }).catch(() => {});
  await page.evaluate(() => window.scrollTo(0, document.body.scrollHeight));
  await page.waitForTimeout(500);
  const before = await page.evaluate(() => window.scrollY);
  await page.locator('section ul > li a').last().click();
  await page.waitForURL(/\/series\/.+/);
  await page.goBack({ waitUntil: 'networkidle' });
  await page.waitForTimeout(1000);
  const after = await page.evaluate(() => window.scrollY);
  check(`戻るとスクロール位置も戻る（${before} → ${after}）`, before > 1000 && Math.abs(after - before) < 200);
  // 全ページを合わせると、すべてのシリーズへのリンクがある
  const hrefs = new Set();
  await page.evaluate(() => sessionStorage.clear());
  let total = 0;
  for (let n = 1; ; n++) {
    const res = await page.goto(`http://app:3000/series${n === 1 ? '' : `?page=${n}`}`, { waitUntil: 'networkidle' });
    if (res.status() !== 200) break;
    const links = await page.locator('section ul > li a').evaluateAll((l) => l.map((a) => a.getAttribute('href')));
    total += links.length;
    for (const href of links) hrefs.add(href);
  }
  check(`全ページで全シリーズへのリンク（${hrefs.size}）`, hrefs.size === total && hrefs.size === 457);
  await browser.close();
  process.exit(failed ? 1 : 0);
}


await page.goto('http://app:3000/series', { waitUntil: 'networkidle' });
const all = ['テストシリーズ', '別のシリーズ', '大型シリーズ', '追加シリーズ1', '追加シリーズ2', '追加シリーズ3'];
const everything = [...all, '別会社のシリーズ'];
check('絞り込む前は全シリーズ', await only(...everything));
check('人気のあるメーカーが先', JSON.stringify(await page.locator('section h2').allInnerTexts()) === JSON.stringify(['テストメーカー', '別会社']));
await search.fill('別の');
check('名前で検索', await only('別のシリーズ'));
await search.fill('テストメーカー');
check('メーカー名で検索', await only(...all));
await genre.click();
check('ジャンルと検索の併用', await only('テストシリーズ'));
await page.locator('section ul > li a').first().click();
await page.waitForURL(/\/series\/.+/);
await page.goBack({ waitUntil: 'networkidle' });
await genre.and(page.locator('[aria-pressed="true"]')).waitFor({ timeout: 5000 }).catch(() => {});
check('戻ると絞り込みが残る', (await search.inputValue()) === 'テストメーカー' && (await only('テストシリーズ')));

await search.fill('どれにも一致しない');
check('0 件の表示', (await names()).length === 0 && (await page.getByText('条件に合うシリーズがありません').count()) === 1);
await page.getByRole('button', { name: '条件を解除' }).click();
check('条件を解除', (await search.inputValue()) === '' && (await only(...everything)));
check('人気、作品数の順に並ぶ', JSON.stringify((await names()).slice(0, 3)) === JSON.stringify(['別のシリーズ', '大型シリーズ', 'テストシリーズ']));

const wide = await (await browser.newContext({ viewport: { width: 1280, height: 800 } })).newPage();
await wide.route('**/*', (route) => (new URL(route.request().url()).hostname === 'app' && !route.request().url().includes('/_next/image') ? route.continue() : route.abort()));
await wide.goto('http://app:3000/series', { waitUntil: 'networkidle' });
const cards = wide.locator('section ul > li');
const visible = async () => (await cards.evaluateAll((list) => list.filter((el) => el.offsetParent).length));
check('広い画面は 1 行だけ', (await cards.count()) === 7 && (await visible()) === 5);
const more = wide.getByRole('button', { name: /残り.*件を表示/ });
check('残りの件数', (await more.innerText()) === '残り2件を表示');
await more.click();
check('残りを開く', (await visible()) === 7);
// どの幅でも、閉じた行は 1 行に収まる
await wide.evaluate(() => sessionStorage.clear());
for (const width of [640, 768, 835, 1023, 1024]) {
  await wide.setViewportSize({ width, height: 800 });
  await wide.reload({ waitUntil: 'networkidle' });
  const tops = await wide.locator('section').first().locator('ul > li').evaluateAll((l) => l.filter((el) => el.offsetParent).map((el) => el.offsetTop));
  check(`幅 ${width}px は 1 行`, tops.length >= 3 && new Set(tops).size === 1);
}

await page.goto('http://app:3000/makers', { waitUntil: 'networkidle' });
const tabs = page.getByRole('navigation', { name: 'さがす方法' });
check('メーカー一覧にも「さがす」のタブがある', (await tabs.getByRole('link', { name: 'シリーズ' }).count()) === 1);
check('メーカーのタブはない', (await tabs.getByRole('link', { name: 'メーカー' }).count()) === 0);

await browser.close();
process.exit(failed ? 1 : 0);
