FROM denoland/deno:2.1.4
WORKDIR /test
COPY supabase/functions/videos-feed/index.ts supabase/functions/videos-feed/index.ts
COPY frontend/src/lib/videoMeta.ts frontend/src/lib/videoMeta.ts
COPY scripts/test_swipe_affiliate_url/test.ts scripts/test_swipe_affiliate_url/test.ts
# 依存を先に取得し、実行時はネットワークなしで動かす
RUN deno cache supabase/functions/videos-feed/index.ts scripts/test_swipe_affiliate_url/test.ts
CMD ["test", "--cached-only", "--no-check", "--allow-env", "scripts/test_swipe_affiliate_url/test.ts"]
