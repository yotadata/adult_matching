FROM mcr.microsoft.com/playwright:v1.49.1-noble
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci --no-audit --no-fund --legacy-peer-deps && npm install --no-save --no-audit --no-fund --legacy-peer-deps playwright@1.49.1
COPY frontend/ ./
# 接続先はテスト内で立てる偽の Supabase。測定 ID は本番の拡張計測の設定を再現するためのもので、
# 実行時はネットワークを切るので何も送られない
ENV NEXT_PUBLIC_SUPABASE_URL=http://127.0.0.1:54999 \
    SUPABASE_INTERNAL_URL=http://127.0.0.1:54999 \
    NEXT_PUBLIC_SUPABASE_ANON_KEY=test-anon-key \
    SUPABASE_SERVICE_ROLE_KEY=test-service-key \
    NEXT_PUBLIC_GA_MEASUREMENT_ID=G-FVMN13HHG6 \
    NEXT_TELEMETRY_DISABLED=1
RUN npm run build
RUN curl -sSf -o /app/gtag.js "https://www.googletagmanager.com/gtag/js?id=G-FVMN13HHG6"
COPY scripts/test_ga4_funnel/e2e.mjs ./
CMD ["node", "e2e.mjs"]
