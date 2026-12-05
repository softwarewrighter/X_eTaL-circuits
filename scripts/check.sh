#!/usr/bin/env bash
# The repository checks: adapter lint + tests, the X_eTaL libraries,
# the icl Rust workspace (tests, no build or clippy warning),
# ASCII-only markdown, CHANGES.md's form.
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
"$root/scripts/adapter-test.sh"
"$root/scripts/xetal-test.sh"
"$root/scripts/icl-test.sh"
"$root/scripts/check-warnings.sh"
cd "$root"
sw-markdown-checker -f "docs/*.md"
sw-markdown-checker -f README.md
for f in xetal/README.md experiments/README.md; do sw-markdown-checker -f "$f"; done
"$root/scripts/check-changes.py" --self-test
"$root/scripts/check-changes.py"
