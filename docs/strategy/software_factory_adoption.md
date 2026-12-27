# software factory の部分導入案と `main` の保護

状態: **適用中**（2026-12-28）。ルールセットは有効にした。検証役と `CLAUDE.md` の節は、この PR のマージで有効になる。
作成日: 2026-12-27

参照元: [addyosmani/factory](https://github.com/addyosmani/factory)（MIT、コミット `8af1165`）

## 1. 結論

- `install.sh` は使わない。考え方を3つだけ、このリポジトリ向けに書き直して移す。
- `main` の保護は、factory の導入と切り離して先に行う。
- 常駐の自動実行（routines）と、Issue を使った作業キューは入れない。

### `install.sh` を使わない理由

コードを読んだ上での予測で、実行はしていない。

- 既存ファイルを上書きしないため、`CLAUDE.md`、`AGENTS.md`、`.claude/settings.json`、`.codex/hooks.json` がスキップされる。factory のルール、禁止設定、フックが有効にならない。
- `gates.sh` はルートの `package.json` などで種類を判定する。このリポジトリでは型・lint・テストが全部スキップされ、`MISCONFIGURED` になる。
- `gates.sh` はホストの npm などを直接使う。「すべて Docker」の方針に合わない。

## 2. 移すもの

| 考え方 | factory での形 | このリポジトリでの形 |
|---|---|---|
| 書いた本人に採点させない | `factory-verifier` エージェント | `.claude/agents/verifier.md`（下の案） |
| 触ると危ない場所を決めておく | `CHARTER.md` の `LOAD_BEARING` | `CLAUDE.md` に一覧を書く |
| 人の確認待ちが溜まったら止める | `STOP_IF` の上限 | `CLAUDE.md` に上限を書く |

### 移さないもの

| もの | 理由 |
|---|---|
| `gates.sh`、`gates.conf` | 上記のとおり。確認は既存の `scripts/test_*/run.sh` と CI を使う |
| `factory:*` ラベル、キュー、実行記録 | 1人の開発には手順が重い。公開リポジトリなので、第三者の Issue をエージェントが読むことにもなる |
| routines、monitor、`factory-fire.yml` | 無人実行は、保護と検証が回ることを確かめてから考える |
| `block-merge.sh` | `.claude/` を含むコマンドへの書き込み判定が、`.claude/worktrees/` 内の作業にも当たる可能性がある |
| `git merge` の禁止 | ブランチに `main` を取り込めなくなる |
| `factory-critic` | 検証役が定着してから、必要なら足す |

### 2.1 検証役（案）

`.claude/agents/verifier.md`:

```markdown
---
name: verifier
description: PR を作る前に、差分を初見で読んで検証する。実装の説明は受け取らない。
tools: Read, Grep, Glob, Bash
---

あなたは実装していない。実装者の説明は使わず、差分とリポジトリから判断する。
ファイルの変更、コミット、push、マージはしない。

受け取るもの: ブランチ名、比較元、完了条件。

1. `git diff <比較元>...HEAD` を全部読む。
2. 変更箇所に対応する確認を自分で実行する（`AGENTS.md` の「確認」の表）。
   本番に接続するスクリプトは実行しない。
3. 追加したテストが、修正を外すと失敗するかを確かめる。確かめられなければ「未確認」と書く。
   外して試すときは `.claude/worktrees/` に一時的な worktree を作り、終わったら削除する。
4. 既存のテストが書き換えられていないかを確認する。
5. 完了条件を文字どおり満たすか、依頼にない変更がないかを確認する。

出力: 判定（合格 / 懸念あり / 不合格）、実行したコマンドと結果、未確認の項目、直すべき点。
迷ったら合格にしない。
```

factory の `factory-verifier` を参考にした。元の版との違い:

- 危険な場所に触れた場合、元は不合格にする。この案では不合格にせず、PR に「要精読」と書く（対話しながら作業するため）。
- 修正を外す確認用のスクリプト（`prove-test.sh`）は移さない。
- Codex には同じ仕組みを用意しない。

### 2.2 `CLAUDE.md` に足す節（案）

```markdown
## 検証と確認待ち

- PR を作る前に `verifier` エージェントで検証し、判定を PR 本文に書く。
  ドキュメントだけの変更は省略できる。
- PR 本文には完了条件を1行で書く。
- 次の場所に触れる PR は、本文の先頭に「要精読」と理由を書く。
  - `supabase/migrations/`、`supabase/functions/`
  - `.github/workflows/`
  - `scripts/` のうち本番のデータを書き換えるもの
  - `frontend/src/app/api/`、認証、アフィリエイトリンクの生成
  - `.claude/`、`.codex/`、`CLAUDE.md`、`AGENTS.md`
- エージェントが作った確認待ちの PR が3件あるときは、新しい作業を始めずに知らせる。
  数えるのは導入日以降に作ったもの。
```

2026-12-27 時点で、開いている PR は14件（うち draft 2件）ある。全部を数えると導入直後から止まるため、導入日以降に限る。古い PR は別に、閉じるか続けるかを決める。

## 3. `main` の保護

### 適用前の状態（2026-12-27）

- `main` への push（PR のマージを含む）は、そのまま本番リリースになる（`apprelease-release.yml`）。
- ブランチ保護はない。ルールセット「main」（ID 10213758）はあるが `disabled`。

### 今のルールセットは、そのまま有効にしない

| 今の設定 | 問題 |
|---|---|
| 対象ブランチの指定が空 | 有効にしても `main` に当たらない |
| 必須チェック3件が、`ci:run-tests` ラベルを付けたときだけ走るジョブ | 対象を `main` にすると、ラベルのない PR はマージできなくなる |
| マージ方法が squash のみ | 最近の運用（マージコミット）と合わない |

### 変更案

| 項目 | 値 |
|---|---|
| 状態 | `active` |
| 対象 | デフォルトブランチ |
| 削除の禁止 | する |
| force push の禁止 | する |
| PR の必須化 | する |
| 必要な承認数 | 0（自分の PR は自分で承認できないため） |
| 帰属のない変更への追加承認 | しない（承認できる人がいないため） |
| マージ方法 | merge、squash |
| 必須チェック | 第1段階では指定しない |
| バイパス | なし |

適用した内容（2026-12-28 に実行し、`main` に3つのルールが当たることを確認した）。

```json
{
  "name": "main",
  "target": "branch",
  "enforcement": "active",
  "bypass_actors": [],
  "conditions": { "ref_name": { "include": ["~DEFAULT_BRANCH"], "exclude": [] } },
  "rules": [
    { "type": "deletion" },
    { "type": "non_fast_forward" },
    {
      "type": "pull_request",
      "parameters": {
        "required_approving_review_count": 0,
        "dismiss_stale_reviews_on_push": false,
        "require_code_owner_review": false,
        "require_last_push_approval": false,
        "required_review_thread_resolution": false,
        "require_extra_approval_for_unattributed_changes": false,
        "allowed_merge_methods": ["merge", "squash"]
      }
    }
  ]
}
```

```bash
gh api -X PUT repos/yotadata/adult_matching/rulesets/10213758 --input ruleset.json
```

戻すときは、GitHub の Settings → Rules で状態を `disabled` にする。

### 影響

- `main` への直接 push ができなくなる。緊急の停止なども PR を通すか、一時的にルールセットを無効にする。
- ワークフロー内に `git push` は見つからなかったので、定期実行への影響はない見込み。

### これだけでは防げないこと

エージェントは手元の `gh` の権限で動くため、ルールセットがあっても PR をマージできる。`.claude/settings.json` に次を足すと、Claude Code からの `gh pr merge` は止まる。

```json
"permissions": { "deny": ["Bash(gh pr merge:*)"] }
```

`gh api` など別の経路は残る。事故を減らすための設定で、完全な防止ではない。

**決定: この禁止は入れない**（5章）。Claude にマージを頼めるままにする。
そのため、頼んでいないマージ（＝本番リリース）を仕組みでは止められない。

### 第2段階: 必須チェック

今の PR チェックは、変更したパスによって走らない。そのまま必須にすると、走らない PR がマージできなくなる。
必須にするなら、全 PR で走る集約ジョブを1つ作り、それだけを指定する。別の PR で扱う。

## 4. 進め方

| 順 | 内容 | 確認 |
|---|---|---|
| 1 | ルールセットの変更 | テスト用の PR がマージ可能と表示される。ルール一覧に `main` が出る |
| 2 | 検証役と `CLAUDE.md` の節を追加（PR） | 次の PR 3件で判定を書く |
| 3 | 3件のあと見直す | 検証役が実際の問題を見つけたか、時間に見合うか |

## 5. 決定事項（2026-12-28）

| 項目 | 推奨 | 判断 |
|---|---|---|
| ルールセットを上の内容で有効にする | する | する |
| `gh pr merge` を禁止する（Claude にマージを頼めなくなる） | する | **しない** |
| 検証役を入れる | 入れる | 入れる |
| 確認待ちの上限 | 3件 | 3件 |
