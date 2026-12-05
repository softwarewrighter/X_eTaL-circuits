#!/usr/bin/env bash
# The icl command (icl/crates/icl-cli), built in release mode and run
# from the repository root, so relative paths name files here.
#   scripts/icl.sh send --model M --prompt TEXT [...] [--out runs/x.jsonl]
#   scripts/icl.sh show runs/x.jsonl
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
cargo build --quiet --release --manifest-path "$root/icl/Cargo.toml" -p icl-cli
exec "$root/icl/target/release/icl" "$@"
