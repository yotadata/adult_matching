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
const names = () => page.locator('section ul > li p:first-of-type').allInnerTexts();
const only = async (...expected) => JSON.stringify((await names()).sort()) === JSON.stringify(expected.sort());
const search = page.getByRole('searchbox');
const genre = page.getByRole('button', { name: 'テストジャンル' });

await page.goto('http://app:3000/series', { waitUntil: 'networkidle' });
check('絞り込む前は全シリーズ', await only('テストシリーズ', '別のシリーズ'));
await search.fill('別の');
check('名前で検索', await only('別のシリーズ'));
await search.fill('テストメーカー');
check('メーカー名で検索', await only('テストシリーズ', '別のシリーズ'));
await genre.click();
check('ジャンルと検索の併用', await only('テストシリーズ'));
await page.locator('section ul > li a').first().click();
await page.waitForURL(/\/series\/.+/);
await page.goBack({ waitUntil: 'networkidle' });
await genre.and(page.locator('[aria-pressed="true"]')).waitFor({ timeout: 5000 }).catch(() => {});
check('戻ると絞り込みが残る', (await search.inputValue()) === 'テストメーカー' && (await only('テストシリーズ')));

await page.goto('http://app:3000/makers', { waitUntil: 'networkidle' });
const tabs = page.getByRole('navigation', { name: 'さがす方法' });
check('メーカー一覧にも「さがす」のタブがある', (await tabs.getByRole('link', { name: 'シリーズ' }).count()) === 1);
check('メーカーのタブはない', (await tabs.getByRole('link', { name: 'メーカー' }).count()) === 0);

await browser.close();
process.exit(failed ? 1 : 0);
