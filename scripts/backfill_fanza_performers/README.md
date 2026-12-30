# 作品 0 件の女優の過去作品の取り込み（試し実行）

`targets.txt` の女優の作品を FANZA API（`digital` の `videoa` / `videoc`）から取り、取り込んだ場合に増えるものを表示する。**書き込みはしない。** 変換は `scripts/ingest_fanza` と同じ `mapFanzaItem` を使い、DB は anon キーで読むだけ。

```bash
bash scripts/backfill_fanza_performers/run.sh
```

内訳は `.tmp/plan.json`（Git 対象外）に出る。worktree からは `BACKFILL_ENV_FILE` で env ファイルを指定する。

テスト:

```bash
docker run --rm -v "$PWD":/w -w /w node:22-alpine node --experimental-strip-types --test scripts/backfill_fanza_performers/plan.test.mjs
```

紐付けの数は、追加する作品の分だけ。`writeVideo` は取り込み済みの作品にも紐付けを足すので、DB にある作品が 0 本でない対象では少なく出る。

## 結果（2026-12-30）

対象 73 人。API の作品 424 本、DB にあるもの 0 本、VR で除外 6 本。

| | すべて | 総集編（出演者 10 人超）を除く |
|---|---:|---:|
| 取り込む作品 | 418 | 309 |
| サンプル動画あり / なし | 247 / 171 | 180 / 129 |
| 作品が付く対象の女優 | 70 | 67 |
| うちサンプル動画がある作品が付く | 60 | 56 |
| 出演の紐付け | 5,083 | 1,205 |
| ジャンルの紐付け | 2,008 | 1,509 |
| 新しく作られる女優 | 729 | 162 |
| 新しいジャンル | 0 | 0 |

- サンプル動画の有無は、API の応答に URL があるかで数えた。**再生できるかは確かめていない。** 2006 年以前の作品には URL がほぼ無い。
- `floor` を指定しない検索では作品が 0 件になる女優がいる（指定すると返る）。[調査の一覧](https://github.com/yotadata/adult_matching/pull/492)の人数より多いのはこのため。

## 本番に入れる前に決めること

- 総集編を入れるか。入れると、総集編だけに出る女優のページが数百増える。
- サンプル動画がない作品を入れるか。
- 書き込みの処理はまだない。作るときは `scripts/data_quality/catalog-write.ts` の `writeVideo` を使う。
- サイトマップ、埋め込み生成、DB の容量と負荷への影響は確かめていない。
