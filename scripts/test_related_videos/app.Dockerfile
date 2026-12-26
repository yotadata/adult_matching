FROM node:22-bookworm
WORKDIR /app
COPY frontend/package.json frontend/package-lock.json frontend/.npmrc ./
RUN npm ci --no-audit --no-fund
COPY frontend/src ./src
COPY frontend/public ./public
COPY frontend/types ./types
COPY frontend/next.config.ts frontend/tsconfig.json frontend/tailwind.config.js frontend/postcss.config.mjs frontend/eslint.config.mjs frontend/sentry.client.config.ts frontend/sentry.edge.config.ts frontend/sentry.server.config.ts ./
# next-env.d.ts は Git 管理外で worktree に無いことがあるので、ここで作る
RUN printf '/// <reference types="next" />\n/// <reference types="next/image-types/global" />\n' > next-env.d.ts
ENV NEXT_TELEMETRY_DISABLED=1 NEXT_PUBLIC_SUPABASE_URL=http://proxy:8000 NEXT_PUBLIC_SUPABASE_ANON_KEY=test-anon-key SUPABASE_SERVICE_ROLE_KEY=test-service-key NEXT_PUBLIC_GA_MEASUREMENT_ID=G-TEST
RUN npx --no-install tsc --noEmit --incremental false && npm run build
CMD ["npx", "next", "start", "-p", "3000", "-H", "0.0.0.0"]
