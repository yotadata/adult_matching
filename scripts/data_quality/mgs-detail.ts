// MGS の詳細ページを解析する。取得できなかった項目は null にして、既存値を残す。
// 読み込み済みの cheerio を受け取るので、通信せずにテストできる。

/**
 * "62min" "120min" → 秒数
 * "1:02:00" → 秒数
 */
function parseDurationSeconds(raw: string | null): number | null {
  if (!raw) return null;
  const minMatch = raw.match(/(\d+)\s*min/i);
  if (minMatch) return parseInt(minMatch[1], 10) * 60;
  const hmsMatch = raw.match(/(\d+):(\d{2}):(\d{2})/);
  if (hmsMatch)
    return (
      parseInt(hmsMatch[1], 10) * 3600 +
      parseInt(hmsMatch[2], 10) * 60 +
      parseInt(hmsMatch[3], 10)
    );
  const msMatch = raw.match(/(\d+):(\d{2})/);
  if (msMatch)
    return parseInt(msMatch[1], 10) * 60 + parseInt(msMatch[2], 10);
  return null;
}

/**
 * "2026/06/11" → "2026-06-11T00:00:00"
 */
function parseMgsDate(raw: string | null): string | null {
  if (!raw) return null;
  const m = raw.trim().match(/(\d{4})\/(\d{2})\/(\d{2})/);
  if (!m) return null;
  return `${m[1]}-${m[2]}-${m[3]}T00:00:00`;
}

/**
 * 価格文字列 → 数値（円）
 * "476円～" → 476
 */
function parsePrice(raw: string | null): number | null {
  if (!raw) return null;
  const m = raw.match(/[\d,]+/);
  if (!m) return null;
  const n = parseInt(m[0].replace(/,/g, ''), 10);
  return isNaN(n) ? null : n;
}

/** MGSアフィリエイトURL生成 */
function toMgsAffiliateUrl(productId: string, affiliateId: string): string | null {
  if (!affiliateId) return null;
  return `https://www.mgstage.com/product/product_detail/${productId}/?aff=${encodeURIComponent(affiliateId)}`;
}

export function parseMgsDetail($: any, productId: string, affiliateId = '') {
  // タイトルは作品の見出しだけから取る。<title> はエラーページや年齢確認ページにもある。
  const title = $('h1.tag').first().text().trim() ||
    $('div.detail_data h1').first().text().trim();

  // ジャケット画像（縦横共通 - MGSは正方形ジャケット）
  const jacketImgSrc =
    $('div.detail_data h2 img.enlarge_image').attr('src') ||
    $('div.detail_data h2 img').first().attr('src') ||
    null;

  // 任意のサムネイルプレフィックスを pb_e_（高画質ジャケット）に変換
  // pf_o1_, pf_o2_, pb_p_ → pb_e_
  const thumbnailLarge = jacketImgSrc
    ? jacketImgSrc.replace(/pf_o\d+_|pb_p_/, 'pb_e_')
    : null;
  const thumbnailSmall = jacketImgSrc ?? null;

  // キャプチャ画像一覧（cap_t1_N_ 形式）
  const imageUrls: string[] = [];
  $('div.sample_img img, ul.sample_images img, div#cap_image img').each((_, el) => {
    const src = $(el).attr('src') || $(el).attr('data-src');
    if (src && src.includes('image.mgstage.com')) imageUrls.push(src);
  });

  // 詳細テーブルのパース（th末尾の「：」を除去して正規化）
  const meta: Record<string, string> = {};
  $('div.detail_data table tr, div.info table tr').each((_, tr) => {
    const th = $(tr).find('th').first().text().trim().replace(/：$/, '');
    const td = $(tr).find('td').first().text().trim();
    if (th) meta[th] = td;
  });

  // 見出しと詳細表の両方が揃わないページは解析失敗として、何も書かない
  if (!title || !['品番', '配信開始日', '収録時間'].some((key) => meta[key])) return null;

  // 出演者（th末尾「：」除去済みのメタテーブルを再走査）
  const performerNames: string[] = [];
  $('div.detail_data table tr, div.info table tr').each((_, tr) => {
    const th = $(tr).find('th').first().text().trim().replace(/：$/, '');
    if (th === '出演') {
      $(tr).find('td a').each((_, a) => {
        const name = $(a).text().trim();
        if (name) performerNames.push(name);
      });
      // リンクなしの場合はテキスト全体を空白・読点で分割
      if (performerNames.length === 0) {
        const tdText = $(tr).find('td').first().text().trim();
        if (tdText)
          performerNames.push(
            ...tdText.split(/[,、\n\r\t　 ]+/).map((s) => s.trim()).filter(Boolean),
          );
      }
    }
  });

  // ジャンル
  const genres: string[] = [];
  $('div.detail_data table tr, div.info table tr').each((_, tr) => {
    const th = $(tr).find('th').first().text().trim().replace(/：$/, '');
    if (th === 'ジャンル') {
      $(tr).find('td a').each((_, a) => {
        const g = $(a).text().trim();
        if (g) genres.push(g);
      });
      if (genres.length === 0) {
        const tdText = $(tr).find('td').first().text().trim();
        if (tdText)
          genres.push(
            ...tdText.split(/[\s　\n\r\t]+/).map((s) => s.trim()).filter(Boolean),
          );
      }
    }
  });

  // 価格（最安値を使用）
  const priceRaw =
    meta['価格'] || meta['販売価格'] || null; // ポイント数は価格ではないので使わない
  const price = parsePrice(priceRaw);

  // 配信開始日
  const releasedAt = parseMgsDate(
    meta['配信開始日'] || meta['発売日'] || meta['商品発売日'] || null,
  );

  // 収録時間
  const durationSeconds = parseDurationSeconds(meta['収録時間'] || null);

  // 品番
  const productCode = (meta['品番'] || productId).trim();

  const productUrl = `https://www.mgstage.com/product/product_detail/${productId}/`;
  const affiliateUrl = toMgsAffiliateUrl(productId, affiliateId);

  return {
    values: {
      external_id: `mgs_${productId}`,
      title,
      description: null,
      // 高画質版の URL は置換で作っている(従来どおり値として扱う)
      thumbnail_url: thumbnailLarge ?? thumbnailSmall,
      thumbnail_vertical_url: thumbnailSmall ?? thumbnailLarge,
      product_released_at: releasedAt,
      duration_seconds: durationSeconds || null,
      director: (meta['監督'] || meta['監督：'])?.trim() || null,
      series: (meta['シリーズ'] || meta['シリーズ：'])?.trim() || null,
      maker: (meta['メーカー'] || meta['メーカー：'])?.trim() || null,
      label: (meta['レーベル'] || meta['レーベル：'])?.trim() || null,
      product_url: productUrl,
      affiliate_url: affiliateUrl,
      price,
      image_urls: imageUrls.length > 0 ? imageUrls : null,
      distribution_code: null,
      maker_code: productCode,
      source: 'mgs',
    },
    genres,
    performers: performerNames,
  };
}
