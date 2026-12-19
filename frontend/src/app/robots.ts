import { MetadataRoute } from 'next';

const SITE_URL = 'https://www.seihekilab.com';

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      {
        // Avoid paid image optimization for the high-volume SEO analysis crawler.
        // An explicit user-agent group must also retain the common exclusions.
        userAgent: 'AhrefsBot',
        allow: '/',
        disallow: [
          '/api/',
          '/contact',
          '/_next/image',
        ],
      },
      {
        userAgent: '*',
        allow: '/',
        disallow: [
          '/api/',
          '/contact',
        ],
      },
    ],
    sitemap: [
      `${SITE_URL}/sitemap/0.xml`,
      `${SITE_URL}/sitemap/1.xml`,
      `${SITE_URL}/sitemap/2.xml`,
      `${SITE_URL}/sitemap/3.xml`,
      `${SITE_URL}/sitemap/4.xml`,
      `${SITE_URL}/sitemap/5.xml`,
    ],
  };
}
