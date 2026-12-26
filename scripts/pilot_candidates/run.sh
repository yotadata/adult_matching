#!/usr/bin/env bash
# 指標を本番から読み取り、順位と公開対象を docs/seo/pilot/runs/<基準日>/ に保存する。本番 DB は読み取りのみ。
# 使い方: AS_OF=YYYY-MM-DD IMPRESSIONS=表示回数.csv GSC_START=日付 GSC_END=日付 GSC_SCOPE="取得した範囲" \
#         ENV_FILE=docker/env/prd.env bash scripts/pilot_candidates/run.sh
# 表示回数の CSV は video_id,impressions。video_id は作品 ID（全体か、1 作品に決まる先頭 8 桁以上）
set -euo pipefail
cd "$(dirname "$0")/../.."
DIR="$PWD/scripts/pilot_candidates"
: "${AS_OF:?基準日を指定する}" "${IMPRESSIONS:?Search Console の表示回数の CSV を指定する}"
: "${GSC_START:?}" "${GSC_END:?}" "${GSC_SCOPE:?Search Console の取得範囲を書く}"
OUT="docs/seo/pilot/runs/$AS_OF"
[ ! -e "$OUT" ] || { echo "$OUT はすでにある。保存済みの結果は上書きしない" >&2; exit 1; }
set -a; source "${ENV_FILE:-docker/env/prd.env}" >/dev/null 2>&1; set +a
export PGURL="host=${POOLER:-$SUPABASE_REGION.pooler.supabase.com} port=5432 user=postgres.$SUPABASE_PROJECT_REF dbname=postgres sslmode=require"
export AS_OF
ROWS="$(grep -v -e '^#' -e '^video_id' "$IMPRESSIONS" | tr -d '\r-' | tr 'A-F' 'a-f')"
! grep -qvE '^[0-9a-f]{8,32},[0-9]+$' <<<"$ROWS" || { echo "表示回数の CSV の形式が違う" >&2; exit 1; }
export IMP="$(tr ',' ':' <<<"$ROWS" | tr '\n' ' ')"
TMP="$(mktemp -d)"; trap 'rm -rf "$TMP"' EXIT
cp "$IMPRESSIONS" "$TMP/impressions.csv"
cp "$DIR/config.json" docs/seo/pilot/publication_review.csv "$TMP/"
printf '{ "as_of": "%s", "search_console": { "start": "%s", "end": "%s", "scope": "%s" } }\n' "$AS_OF" "$GSC_START" "$GSC_END" "$GSC_SCOPE" > "$TMP/meta.json"
query() {
  { echo "BEGIN TRANSACTION READ ONLY;"; echo "SET LOCAL statement_timeout='180s';"; cat "$DIR/$1"; echo "ROLLBACK;"; } |
    docker run --rm -i -e PGURL -e PGPASSWORD -e IMP -e AS_OF postgres:17 \
      sh -c 'psql "$PGURL" -X -q --csv -v ON_ERROR_STOP=1 -v imp="$IMP" -v as_of="$AS_OF"'
}
query matches.sql > "$TMP/matches.csv"
query extract.sql > "$TMP/metrics.csv"
docker run --rm -v "$DIR:/app:ro" -v "$TMP:/run-dir" node:24-alpine node /app/select.mjs /run-dir
mkdir -p "$OUT" && cp "$TMP"/* "$OUT/"
echo "保存: $OUT"
