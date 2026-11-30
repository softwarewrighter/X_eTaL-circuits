#!/usr/bin/env bash
# How much of the model's behavior the circuit alone keeps (xetal/Faithfulness),
# from two directories of faithful runs (seed-N each, made by just faithful,
# --seeds heldout for the second):
#   scripts/faithfulness.sh FINDING_DIR HELDOUT_DIR [OUT_DIR]
# Prints the report; with OUT_DIR also writes kept.svg (what each subgraph
# keeps) and parts.svg (each circuit head's and edge's share) there.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ $# -ge 2 ] && [ $# -le 3 ] || { sed -n 2,7p "$0" >&2; exit 2; }
runs() {
    local dir; dir="$(cd "$1" && pwd)"
    find "$dir" -maxdepth 1 -type d -name 'seed-*' | sed 's/.*seed-//' | sort -n \
        | sed "s|^|$dir/seed-|" | tr '\n' ' ' | sed 's/ $//'
}
found="$(runs "$1")"; held="$(runs "$2")"
[ -n "$found" ] && [ -n "$held" ] || { echo "faithfulness: no seed-N runs" >&2; exit 2; }
xt() { "$root/scripts/xt" eval -e "\"fa:\" u_se< \"Faithfulness\"
$1"; }
printf '%s\n' "$(xt "fa:r_eport (\"$found\", \"$held\")")"
if [ $# -eq 3 ]; then
    mkdir -p "$3"
    printf '%s\n' "$(xt "fa:s_vgKept (\"$found\", \"$held\")")" > "$3/kept.svg"
    printf '%s\n' "$(xt "fa:s_vgParts (\"$found\", \"$held\")")" > "$3/parts.svg"
fi
