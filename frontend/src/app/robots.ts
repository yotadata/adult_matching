import { MetadataRoute } from 'next';

const SITE_URL = 'https://www.seihekilab.com';

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      {
        // Exclude only the high-volume SEO and AI crawlers.
        // Other agents retain the existing wildcard policy below.
        userAgent: ['AhrefsBot', 'SemrushBot', 'GPTBot', 'ClaudeBot'],
        disallow: '/',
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
