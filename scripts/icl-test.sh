#!/usr/bin/env bash
# The icl/ Rust workspace: rustfmt check and the tests. The default
# tests make no network call; ICL_LIVE_TESTS=1 adds the test against a
# local server (ICL_BASE_URL, ICL_MODEL).
set -euo pipefail
cd "$(cd "$(dirname "$0")/.." && pwd)/icl"
cargo fmt --all --check
cargo test --quiet --workspace
