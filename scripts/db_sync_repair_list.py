#!/usr/bin/env python3
"""
supabase/migrations/*_remote_only_stub.sql のタイムスタンプを抽出し、
両デプロイワークフローの repair リスト（for v in ... ; do ブロック）を自動同期する。
"""
import re
import sys
from pathlib import Path

WORKFLOWS = [
    ".github/workflows/apprelease-release.yml",
    ".github/workflows/cicd-deploy-db.yml",
]

def main(repo_root: Path):
    migrations_dir = repo_root / "supabase" / "migrations"
    stubs = sorted(migrations_dir.glob("*_remote_only_stub.sql"))
    versions = [f.name.split("_")[0] for f in stubs]

    if not versions:
        print("remote_only_stub ファイルが見つかりません。スキップします。")
        return

    for rel_path in WORKFLOWS:
        workflow = repo_root / rel_path
        if not workflow.exists():
            print(f"スキップ（ファイルなし）: {rel_path}")
            continue

        content = workflow.read_text()

        # "for v in ... ; do" の複数行ブロックにマッチ（行継続 \ を含む）
        pattern = re.compile(r'([ \t]*)for v in [\s\S]*?; do')
        match = pattern.search(content)
        if not match:
            print(f"  repair ブロックが見つかりません: {rel_path}", file=sys.stderr)
            continue

        indent = match.group(1)
        pad = " " * (len(indent) + len("for v in "))

        # バージョンリストを行継続形式で組み立て
        lines = []
        for i, v in enumerate(versions):
            if i == 0:
                prefix = f"{indent}for v in "
            else:
                prefix = pad
            suffix = "; do" if i == len(versions) - 1 else " \\"
            lines.append(f"{prefix}{v}{suffix}")
        new_block = "\n".join(lines)

        new_content = content[:match.start()] + new_block + content[match.end():]
        workflow.write_text(new_content)
        print(f"  更新しました: {rel_path}")

    print(f"\n✅ repair リストを同期しました（{len(versions)} 件）")


if __name__ == "__main__":
    repo_root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent.parent
    main(repo_root)
