FROM mcr.microsoft.com/playwright:v1.49.1-noble
WORKDIR /test
RUN npm init -y >/dev/null && npm install --no-audit --no-fund playwright@1.49.1 esbuild@0.24.2 react@19.1.0 react-dom@19.1.0
COPY frontend/src/lib/affiliateLinks.ts frontend/src/lib/analytics.ts src/lib/
COPY frontend/src/components/AffiliateTracker.tsx src/components/
COPY scripts/test_affiliate_tracking/harness.tsx scripts/test_affiliate_tracking/e2e.mjs ./
CMD ["node", "e2e.mjs"]
