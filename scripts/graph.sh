#!/usr/bin/env bash
# Draw a circuit as a layered graph (xetal/Graph): a panel per input of the
# receiver (query, key, value), a row per layer, senders below receivers:
#   scripts/graph.sh CIRCUIT.toml [OUT.svg]
# CIRCUIT.toml is a file like experiments/circuits/gpt2-induction.toml. Without
# OUT the SVG goes to standard output.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
[ $# -ge 1 ] && [ $# -le 2 ] || { sed -n 2,6p "$0" >&2; exit 2; }
[ -f "$1" ] || { echo "graph: no circuit file $1" >&2; exit 2; }
circuit="$(cd "$(dirname "$1")" && pwd)/$(basename "$1")"
svg="$("$root/scripts/xt" eval -e "\"gr:\" u_se< \"Graph\"
gr:s_vg \"$circuit\"")"
if [ $# -eq 2 ]; then printf '%s\n' "$svg" > "$2"; else printf '%s\n' "$svg"; fi
