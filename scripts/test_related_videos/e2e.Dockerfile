FROM mcr.microsoft.com/playwright:v1.49.1-noble
WORKDIR /test
RUN npm init -y >/dev/null && npm install --no-audit --no-fund playwright@1.49.1
COPY scripts/test_related_videos/e2e.mjs ./
CMD ["node", "e2e.mjs"]
