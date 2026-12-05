# experiments/

Declarative experiment specifications: prompts, prompt pairs,
interventions and metrics, shared by the adapter and the X_eTaL
analysis. Outputs go to `runs/`, which is not committed.

## circuits/

Circuits to draw on the model map (`just map`), one TOML file each,
every value a list of strings: `name`, `model`, `source` (where the
circuit comes from), `heads` (layer.head by the model's numbers, from
0) with their `roles`, each head's `head_evidence` level and its
`head_basis` (each method's verdict), and `edges` ("a b": a feeds b) with one
`evidence` level each, the input of b it enters (`edge_inputs`: q, k or
v), its sign (`edge_signs`: `+` when a pushes b toward the behavior, `-`
when away) and its basis (`edge_basis`). `just graph` draws the same
file as a layered graph, one panel per input:

| Level | Drawn | Means |
| ----- | ----- | ----- |
| observed | dashed | an attention pattern or attribution score only |
| tested | solid | an intervention moves the margin, against matched random controls |
| confirmed | thick | also on held-out prompts |

`circuits/gpt2-induction.toml` has the previous-token head 4.11, the
induction heads 5.1, 5.5, 6.9, 7.2 and 7.10, and six more heads the
interventions found; all twelve are confirmed, and a test checks each
level and basis against the runs. Its edges are every edge between
those heads that path patching passes on the finding seeds (22, all
confirmed on the held-out seeds), checked against the edge runs the
same way.

`circuits/gpt2-induction-extended.toml` adds the ten heads outside it
that have confirmed edges into it (1.0, 2.2, 2.9, 3.0, 3.3, 3.7, 4.7,
5.6, 6.6, 6.7) and every edge among all 22 heads that path patching
passes (64, all confirmed). The outside heads pass no head
intervention alone; each takes the level of its edges. Path patching
tested 83 of the 648 possible edges among the 22 heads, those edge
attribution ranked highest; the other 565 were never tested, so the
file does not list them. A test derives its heads and edges from the
runs.

## induction.toml

Does GPT-2 Small's output need its induction heads? The clean prompt
is a beginning token, then 16 distinct random tokens, then the same 16
again. Its corrupted twin replaces the second copy with 16 fresh
tokens, so the two line up position by position and the twin gives
nothing to copy. The metric, at each second-copy position, is the
logit of the clean prompt's next token minus the logit of the twin's
next token there, averaged over the positions. The finding seeds
choose heads; the held-out seeds only check them.

```bash
just baseline --experiment experiments/induction.toml --seed 0 --out runs/baseline-0
```

writes a run directory: `run.toml` (the model, revision, libraries,
seed and both prompts' tokens) and the metric per position for the
clean prompt (`clean_ld`) and its twin (`corrupt_ld`), each as `.xta`
and `.txt`. On GPT-2 Small the clean mean is about 14 to 18 and the
twin's about 0 to 2.5: the gap that ablating or patching a head can
close.

```bash
just ablate --experiment experiments/induction.toml --out runs/ablate            # the finding seeds
just ablate --experiment experiments/induction.toml --seeds heldout --out runs/ablate-heldout
```

switches off each head in turn on the clean prompt and records how much
the mean logit difference drops: `zero_effect` (the head's output set to
0) and `mean_effect` (set to its mean over the finding seeds' twins), a
layer x head matrix each, one run per seed (`seed-N`). A positive
effect means the output needs the head. These effects are not yet
compared with random controls, so they name candidates.
`fixtures/gpt2-induction-ablation` holds the finding seeds' runs.

```bash
just patch --experiment experiments/induction.toml --out runs/patch            # the finding seeds
```

copies one activation between the twins at a time. *Denoising* runs the
twin with one activation from the clean prompt and records the fraction
of the clean-twin gap it restores; *noising* runs the clean prompt with
one activation from the twin and records the fraction it destroys. Each
run (`seed-N`) holds `resid_denoise` (the residual stream entering each
layer, at each position), `head_denoise` and `head_noise` (each head's
output, layer x head), and `position_denoise` (the six most restoring
heads, named in `run.toml`'s `leading_heads`, position by position).
`fixtures/gpt2-induction-patch` holds the finding seeds' runs.

```bash
just controls --experiment experiments/induction.toml --out runs/controls
just verdict runs/ablate runs/patch runs/controls
```

`just controls` makes, for each head and seed, 20 changes to the head's
output of the same size as the real mean ablation's and denoising's, in
random directions (`mean_control`, `denoise_control`: control x layer x
head). `just verdict` lists the heads whose mean effect is at least 5%
and beats every control (docs/design.md, D17).
`fixtures/gpt2-induction-controls` holds the finding seeds' controls.

```bash
just confirm fixtures/gpt2-induction fixtures/gpt2-induction-heldout
```

reruns nothing: it reads the finding seeds' runs (`PREFIX-ablation`,
`PREFIX-patch`, `PREFIX-controls`) and the held-out seeds' runs of the
same three, and gives each head that passes on the finding seeds its
verdict: confirmed when it passes again on the held-out seeds, tested
only when it does not (docs/design.md, D18). The held-out runs are made
with `--seeds heldout`; `fixtures/gpt2-induction-heldout-*` hold them.

## induction-edges.toml

Which paths between heads to test (docs/design.md, D19). A sender is a
head `layer.head` or `embed`; a receiver is a head's query, key or
value input `layer.head.q|k|v` or `logits`; an edge `"4.11 5.1.k"` goes
to a later layer. GPT-2 Small has 29,089 such edges. The file names its
base experiment (`induction.toml`, for the prompts, metric, seeds and
controls), the senders and receivers in scope, the inputs, how many
edges to path-patch (the top 200 of each metric by edge attribution), and edges
always path-patched: here the circuit's, 4.11 into each induction
head's key.

```bash
just pathpatch --experiment experiments/induction.toml --seeds 0 --out runs/paths
```

path-patches every edge (docs/design.md, D20): a sender's clean output
reaches one receiver only, on the twin. For a receiver's key the twin
is the *key twin* (BOS, the fresh tokens, then the clean second copy),
for queries, values and the logits it is the usual twin. Queries and
keys are measured by the receiving head's attention score at the
induction target, values and the logits by the logit difference; each
as the fraction of its gap restored. Each run (`seed-N`) holds
`edge_effect`, a sender x receiver matrix (`senders` and `receivers`
named in `run.toml`), about 10 minutes per seed on a CPU.
`fixtures/gpt2-induction-paths` holds seed 0.

```bash
just attribute --experiment experiments/induction.toml --out runs/attribution
just choose --edges experiments/induction-edges.toml --runs runs/attribution
```

`attribute` estimates every edge's path-patching effect at once, by edge
attribution (docs/design.md, D21): the sender's difference dotted with
the gradient of the receiver's metric, on the same twin. It takes
seconds per seed, against minutes, and is close to path patching: on
seed 0, correlations of 0.98 (score edges) and 0.999 (logit edges), and
the same sign on each metric's 200 largest edges. It is an estimate,
not evidence: an edge counts only once path patching and its controls
say so. Each run holds `edge_attribution` (fractions, like
`edge_effect`) and `receiver_gap` (each receiver's gap in its metric's
units). `choose` prints the edges to path-patch, one per line: the
largest changes in each metric's units (attention score for queries
and keys, logit difference for values and the logits), plus the
`always` edges. Fractions are not used to rank, because a head whose
score barely differs between the twins turns any change into a huge
fraction. `fixtures/gpt2-induction-attribution` holds the finding seeds.

```bash
just edgepatch --edges experiments/induction-edges.toml --attribution fixtures/gpt2-induction-attribution --out runs/edges
just edge-verdict runs/edges images/gpt2-edges
```

`edgepatch` path-patches the chosen edges on each seed, each with 20
matched random controls (docs/design.md, D22): the sender's difference
replaced by one of the same length at each position, in a random
direction, added to the same receiver on the same twin. Each run holds
`edge_effect` (edge), `edge_control` (control x edge) and `edge_gap`
(each edge's receiver's gap in its metric's units), with the edges
named in `run.toml`; about two minutes a seed on a CPU.
`edge-verdict` (X_eTaL, `xetal/EdgeEffects`) says which pass.
`fixtures/gpt2-induction-edges` holds the finding seeds.

```bash
just faithful --experiment experiments/induction.toml --circuit experiments/circuits/gpt2-induction.toml \
  --also 1.0,2.2,2.9,3.0,3.3,3.7,4.7,5.6,6.6,6.7 --out runs/faithful
just faithfulness runs/faithful runs/faithful-heldout images/gpt2-faithfulness
```

`faithful` runs the clean prompt with only a subgraph of the model kept
(docs/design.md, D24): every head outside it writes its mean output
(as mean ablation does), and a path between kept heads that is not one
of its edges carries the sender's mean to that one input. The
embeddings and MLPs are always kept. Each run (`seed-N`) holds
`subgraph_ld`, the mean logit difference of every subgraph named in
`run.toml`'s `subgraphs`: the model, none, the circuit, its heads with
every path among them, those heads with the `--also` heads (`outside`),
the model without the circuit, each circuit head and edge removed, and
20 random subgraphs of the circuit's size (`random_heads`,
`random_edges`), with and without their edges. About 15 seconds a seed
on a CPU. `faithfulness` (X_eTaL, `xetal/Faithfulness`) reports what
each keeps on the finding and held-out runs, and the verdicts.
`fixtures/gpt2-induction-faithfulness` and
`fixtures/gpt2-induction-heldout-faithfulness` hold both seed sets.
