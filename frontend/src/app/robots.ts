import { MetadataRoute } from 'next';

const SITE_URL = 'https://www.seihekilab.com';

export default function robots(): MetadataRoute.Robots {
  return {
    rules: [
      {
        // Exclude only the high-volume SEO and AI crawlers.
        // Other agents retain the existing wildcard policy below.
        userAgent: ['AhrefsBot', 'SemrushBot', 'GPTBot', 'ClaudeBot', 'SERankingBacklinksBot', 'Amazonbot'],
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
    sitemap: [`${SITE_URL}/sitemap.xml`],
  };
}

