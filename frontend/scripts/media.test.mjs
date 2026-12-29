import assert from 'node:assert/strict';
import test from 'node:test';
import { resolvePreview, resolveProductUrl } from '../src/lib/videoMeta.ts';
import { isFanzaImage, isNowPrinting, resolveThumbnail, sampleImageFor, thumbnailChain, watchLandscapeSample, watchThumbnail } from '../src/utils/thumbnail.ts';

const mp4 = 'https://sample.mgstage.com/sample/a/b/c.mp4';
const lite = 'https://www.dmm.co.jp/litevideo/-/part/=/cid=abc/size=720_480/';

test('MGS は FANZA の埋め込みではなく mp4 を使う', () => {
  assert.deepEqual(resolvePreview({ source: 'mgs', externalId: 'mgs_X-1', sampleVideoUrl: mp4 }), { type: 'mp4', url: mp4 });
});

test('http のサンプルURLは https にする', () => {
  const result = resolvePreview({ source: 'mgs', sampleVideoUrl: mp4.replace('https:', 'http:') });
  assert.equal(result?.url, mp4);
});

test('FANZA 系はサンプルがあれば litevideo を使う', () => {
  for (const source of ['FANZA', 'FANZA_AMATEUR']) {
    const result = resolvePreview({ source, externalId: 'abc', sampleVideoUrl: lite });
    assert.equal(result?.type, 'iframe');
    assert.match(result.url, /litevideo.*affi_id=yotadata2-001\/cid=abc\//);
  }
});

test('サンプルURLが無ければどの提供元でもプレビューを出さない', () => {
  for (const source of ['mgs', 'FANZA', 'FANZA_AMATEUR', null]) {
    assert.equal(resolvePreview({ source, externalId: 'abc', sampleVideoUrl: null }), null);
  }
});

test('MGS はサンプル1枚目を使い、ジャケットを予備にする。欠損は null', () => {
  const url = 'https://image.mgstage.com/images/a/b/pb_e_c.jpg';
  const sample = 'https://image.mgstage.com/images/a/b/cap_e_0_c.jpg';
  // source が欠けた応答でも URL の形で判定する
  for (const source of ['mgs', null]) {
    assert.deepEqual(resolveThumbnail({ source, thumbnail_url: url }), { primary: sample, fallback: url });
  }
  const other = 'https://image.mgstage.com/images/a/b/pf_o1_c.jpg';
  assert.deepEqual(resolveThumbnail({ source: 'mgs', thumbnail_url: other }), { primary: other, fallback: null });
  assert.deepEqual(resolveThumbnail({ source: 'mgs', thumbnail_url: null }), { primary: null, fallback: null });
});

test('NOW PRINTING 画像は縮小後の寸法でも判定し、通常の画像は除外する', () => {
  for (const [w, h] of [[90, 122], [40, 54], [42, 57]]) assert.equal(isNowPrinting(w, h), true);
  for (const [w, h] of [[45, 45], [100, 100], [360, 488], [0, 0]]) assert.equal(isNowPrinting(w, h), false);
});

test('背景画像の判定は NOW PRINTING と読み込み失敗だけを通知し、解除後は通知しない', () => {
  const probe = (w, h) => {
    const img = { naturalWidth: w, naturalHeight: h, src: '', onload: null, onerror: null };
    let calls = 0;
    const stop = watchThumbnail('https://example.com/a.jpg', () => calls++, () => img);
    return { img, stop, calls: () => calls };
  };
  const placeholder = probe(90, 122);
  placeholder.img.onload();
  assert.equal(placeholder.calls(), 1);
  const normal = probe(147, 200);
  normal.img.onload();
  assert.equal(normal.calls(), 0);
  normal.img.onerror();
  assert.equal(normal.calls(), 1);
  normal.stop();
  assert.equal(normal.img.onload, null);
  assert.equal(normal.img.onerror, null);
});

test('MGS の商品URLは source が欠けても al.fanza でラップしない', () => {
  const productUrl = 'https://www.mgstage.com/product/product_detail/876DKTR-004/?aff=X';
  for (const source of ['mgs', 'exploitation_tag', null]) {
    const url = new URL(resolveProductUrl({ source, productUrl }));
    assert.equal(url.hostname, 'www.mgstage.com');
    assert.equal(url.searchParams.get('aff'), 'X');
  }
});

test('source が欠けても MGS 作品は FANZA の埋め込みにしない', () => {
  for (const params of [{ externalId: 'mgs_538SWEET-082', sampleVideoUrl: mp4 }, { externalId: 'x', sampleVideoUrl: mp4 }]) {
    assert.deepEqual(resolvePreview({ source: null, ...params }), { type: 'mp4', url: mp4 });
  }
});

test('素人作品は 100px の jm.jpg より先に 300px の jp.jpg を予備にする', () => {
  const base = 'https://pics.dmm.co.jp/digital/amateur/abc1/abc1';
  const large = `https://awsimgsrc.dmm.co.jp/pics_dig/digital/amateur/abc1/abc1jp-001.jpg?q=85`;
  const chain = [`${base}jp.jpg`, `${base}jm.jpg`];
  assert.deepEqual(
    resolveThumbnail({ source: 'FANZA_AMATEUR', thumbnail_url: `${base}jm.jpg`, image_urls: [`${base}js-001.jpg`] }),
    { primary: large, fallback: chain },
  );
  const withoutSamples = resolveThumbnail({ source: 'FANZA_AMATEUR', thumbnail_url: `${base}jm.jpg` });
  assert.deepEqual(withoutSamples.fallback, chain);
  assert.deepEqual(thumbnailChain(withoutSamples.primary, withoutSamples.fallback), [`${base}jp-001.jpg`, ...chain]);
});

const pkg = 'https://pics.dmm.co.jp/digital/video/h_1abc00001/h_1abc00001pl.jpg';
const sample = 'https://pics.dmm.co.jp/digital/video/h_1abc00001/h_1abc00001jp-1.jpg';

test('サンプル画像の URL はパッケージ画像からだけ作る', () => {
  assert.equal(sampleImageFor(pkg), sample);
  assert.equal(sampleImageFor(pkg.replace('pl.jpg', 'ps.jpg')), sample);
  assert.equal(sampleImageFor(sample), null);
  assert.equal(sampleImageFor('https://pics.dmm.co.jp/digital/amateur/abc001/abc001jp.jpg'), null);
});

function probeSample(width, height, sampleWidth, sampleHeight) {
  const found = [];
  let created = null;
  watchLandscapeSample(pkg, width, height, (url) => found.push(url), () => {
    created = { onload: null, onerror: null, src: '', naturalWidth: sampleWidth, naturalHeight: sampleHeight };
    return created;
  });
  created?.onload?.();
  return { found, requested: created?.src ?? null };
}

test('縦長のパッケージは横長のサンプル画像に差し替える', () => {
  assert.deepEqual(probeSample(560, 800, 800, 450), { found: [sample], requested: sample });
});

test('横長のパッケージはサンプル画像を読みに行かない', () => {
  assert.deepEqual(probeSample(800, 538, 800, 450), { found: [], requested: null });
});

test('サンプルが無く NOW PRINTING が返る場合は差し替えない', () => {
  assert.deepEqual(probeSample(560, 800, 90, 122).found, []);
  assert.deepEqual(probeSample(560, 800, 300, 300).found, []);
});

test('直接表示するのは FANZA の画像だけ', () => {
  assert.ok(isFanzaImage('https://pics.dmm.co.jp/digital/video/a/aps.jpg'));
  assert.ok(isFanzaImage('https://awsimgsrc.dmm.co.jp/pics_dig/digital/video/a/apl.jpg'));
  assert.ok(!isFanzaImage('https://image.mgstage.com/images/a.jpg'));
  assert.ok(!isFanzaImage('https://pics.dmm.co.jp.example.com/a.jpg'));
  assert.ok(!isFanzaImage('/quiz/a.png'));
});
