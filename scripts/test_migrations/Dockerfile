# 全マイグレーションを当てるための DB。本番と同じく pgvector と pg_cron を使う
FROM pgvector/pgvector:pg15
RUN apt-get update -q && apt-get install -y -q postgresql-15-cron && rm -rf /var/lib/apt/lists/*
