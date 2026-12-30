FROM node:20-bookworm

ENV NODE_ENV=production \
    NEXT_TELEMETRY_DISABLED=1 \
    NODE_PATH=/opt/ingest/node_modules

WORKDIR /workspace

# cheerio を追加（HTMLパーサー）
# 日ごとの実行(run-days.mjs)が取り込みの記録に使う
RUN apt-get update && apt-get install -y --no-install-recommends postgresql-client && rm -rf /var/lib/apt/lists/*

RUN mkdir -p /opt/ingest && \
    cd /opt/ingest && \
    npm init -y && \
    npm install @supabase/supabase-js dotenv axios ws cheerio && \
    npm install -g tsx

CMD ["tsx", "scripts/ingest_mgs/index.ts"]
