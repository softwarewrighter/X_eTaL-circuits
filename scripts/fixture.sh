#!/usr/bin/env bash
# Regenerate the committed fixtures, GPT-2 Small at its pinned revision, seed 0:
#   fixtures/gpt2-induction       BOS + 8 random tokens repeated (17 positions),
#                                 layers 0 and 5, both file formats
#   fixtures/gpt2-induction-full  BOS + 16 random tokens repeated (33 positions),
#                                 all 12 layers (the head scores and the model map)
set -euo pipefail
root="$(cd "$(dirname "$0")/.." && pwd)"
out="$root/fixtures/gpt2-induction"
rm -rf "$out"
"$root/scripts/capture.sh" --out "$out" --seed 0 --length 8 --layers 0,5 --safetensors
out="$root/fixtures/gpt2-induction-full"
rm -rf "$out"
"$root/scripts/capture.sh" --out "$out" --seed 0 --length 16
# fixtures/gpt2-induction-ablation  each head zero- and mean-ablated, the finding
#                                   seeds of experiments/induction.toml (seed-N)
out="$root/fixtures/gpt2-induction-ablation"
rm -rf "$out"
"$root/scripts/ablate.sh" --experiment "$root/experiments/induction.toml" --out "$out"
# fixtures/gpt2-induction-patch     activation patching, the finding seeds (seed-N)
out="$root/fixtures/gpt2-induction-patch"
rm -rf "$out"
"$root/scripts/patch.sh" --experiment "$root/experiments/induction.toml" --out "$out"
# fixtures/gpt2-induction-controls  matched random controls, the finding seeds (seed-N)
out="$root/fixtures/gpt2-induction-controls"
rm -rf "$out"
"$root/scripts/controls.sh" --experiment "$root/experiments/induction.toml" --out "$out"
# fixtures/gpt2-induction-heldout-*  the same three on the held-out seeds
for kind in ablate patch controls; do
    name="$kind"; [ "$kind" = ablate ] && name=ablation
    out="$root/fixtures/gpt2-induction-heldout-$name"
    rm -rf "$out"
    "$root/scripts/$kind.sh" --experiment "$root/experiments/induction.toml" --seeds heldout --out "$out"
done
# fixtures/gpt2-induction-paths     path patching of every edge, seed 0
out="$root/fixtures/gpt2-induction-paths"
rm -rf "$out"
"$root/scripts/pathpatch.sh" --experiment "$root/experiments/induction.toml" --seeds 0 --out "$out"
# fixtures/gpt2-induction-attribution  edge attribution of every edge, the finding seeds
out="$root/fixtures/gpt2-induction-attribution"
rm -rf "$out"
"$root/scripts/attribute.sh" --experiment "$root/experiments/induction.toml" --out "$out"
# fixtures/gpt2-induction-edges  the chosen edges path-patched with controls, the finding seeds
out="$root/fixtures/gpt2-induction-edges"
rm -rf "$out"
"$root/scripts/edgepatch.sh" --edges "$root/experiments/induction-edges.toml" \
    --attribution fixtures/gpt2-induction-attribution --out "$out"
# fixtures/gpt2-induction-heldout-edges  the same edges with controls, the held-out seeds
out="$root/fixtures/gpt2-induction-heldout-edges"
rm -rf "$out"
"$root/scripts/edgepatch.sh" --edges "$root/experiments/induction-edges.toml" \
    --attribution fixtures/gpt2-induction-attribution --seeds heldout --out "$out"
# fixtures/gpt2-induction-faithfulness and gpt2-induction-heldout-faithfulness  the circuit and
# other subgraphs kept, on the finding and the held-out seeds;
# --also: the heads outside the circuit with confirmed edges into it (a test derives them)
also="1.0,2.2,2.9,3.0,3.3,3.7,4.7,5.6,6.6,6.7"
for set in finding heldout; do
    out="$root/fixtures/gpt2-induction-faithfulness"
    [ "$set" = heldout ] && out="$root/fixtures/gpt2-induction-heldout-faithfulness"
    rm -rf "$out"
    "$root/scripts/faithful.sh" --experiment "$root/experiments/induction.toml" \
        --circuit experiments/circuits/gpt2-induction.toml --also "$also" --seeds "$set" --out "$out"
done
# fixtures/gpt2-induction-extended-faithfulness and gpt2-induction-extended-heldout-faithfulness
# the circuit with the heads outside it that feed it, and every confirmed edge among them
# (experiments/circuits/gpt2-induction-extended.toml), on the finding and the held-out seeds
for set in finding heldout; do
    out="$root/fixtures/gpt2-induction-extended-faithfulness"
    [ "$set" = heldout ] && out="$root/fixtures/gpt2-induction-extended-heldout-faithfulness"
    rm -rf "$out"
    "$root/scripts/faithful.sh" --experiment "$root/experiments/induction.toml" \
        --circuit experiments/circuits/gpt2-induction-extended.toml --seeds "$set" --out "$out"
done
