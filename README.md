<p align="center">
  <img src="https://raw.githubusercontent.com/softwarewrighter/X_eTaL/main/images/xetal-logo-yellow.png" alt="X_eTaL: X underlined, a raised e, T, a raised a, L" width="122">
</p>

<p align="center">
  <b><a href="https://softwarewrighter.github.io/X_eTaL-circuits/">The live demo</a></b>
  -- an introduction, then GPT-2 Small's model map, every head's attention, the scores and the interventions, drawn by X_eTaL
  <br>
  <a href="https://blog.softwarewrighter.com/series/#array-languages">Read the blog series on array languages</a>
  -- posts on X_eTaL and array languages
  <br>
  <a href="https://blog.softwarewrighter.com/series/#deep-learning">Read the Deep Learning blog series</a>
  -- research papers reproduced and analyzed in X_eTaL, this one among them
</p>

<p align="center">
  <a href="https://softwarewrighter.github.io/X_eTaL-circuits/map.html"><img src="images/demo.png" alt="The live demo: GPT-2 Small's model map, heads colored by their scores, with the induction circuit drawn over it" width="720"></a>
</p>

# X_eTaL-circuits

Find, test and draw *circuits* inside language models, with
[X_eTaL](https://github.com/softwarewrighter/X_eTaL) as the analysis
and visualization language.

A circuit is a set of model components, such as attention heads, MLP
features and the residual-stream paths between them, that cooperate
to produce one behavior. Known examples are an induction head
copying the token that followed an earlier match, and the
key-value associative memory that lets a model learn a mapping like
`good -> foo, bad -> bar` from a few examples in its prompt. Circuits
are not separate programs the model switches between. They are
descriptions of mechanisms inside one fixed, learned computation, and
they can only be found by experiment.

New to this? [`docs/eli5.md`](docs/eli5.md) explains the paper and this
repository in plain words.

> An attention map shows where a model looks. A circuit shows what
> the model needs.

The work here follows the causal method of "A Circuit for In-Context
Learning" (arXiv:2611.05344):

1. **Twin prompts** that differ in exactly one controlled way (swap a
   label, swap a sentence's class), with their tokens lined up.
2. **A continuous measure**: the margin
   `log P(correct) - log P(incorrect)`, not just right or wrong.
3. **Interventions**: activation patching, head ablation and
   steering, swept over layers, heads, positions and Q/K/V. Each
   result is compared with matched random controls.
4. **A circuit graph**, whose edges are tested by path patching and
   validated for faithfulness, completeness and minimality on
   held-out prompts.

These are array computations, a natural fit for an array language. A
patching sweep is a layer x head effect matrix, and an attention
capture is an L x H x T x T tensor. X_eTaL does the slicing,
statistics, graph discovery and drawing. A small adapter (Python
with TransformerLens, at first) runs the model and exposes its
internals.

## Studies

| Model                    | Question                                                         |
| ------------------------ | ---------------------------------------------------------------- |
| GPT-2 Small              | where are the induction heads, and which ones are needed?         |
| local models via Ollama  | do they learn arbitrary labels from examples, and reverse them?   |
| Qwen3-4B-Base            | are the paper's writers, readers, gate and brakes found here too? |
| X_eTaL code              | does the same mechanism carry over to programming-language examples? |
| a tiny trained transformer | in what order do circuit parts appear during training?          |
| Baby Dragon Hatchling    | does a model designed to be inspected make circuits easier to find? |

## Capturing a model run

The adapter runs a model through TransformerLens and writes a
*capture*: a directory with the attention patterns (`attn.xta`, layer
x head x query x key), the last position's logits (`logits.xta`), and
`capture.toml`, which holds the model, its revision, library versions,
the seed, the prompt and its tokens. The arrays are XTLARR01 files
(f32), optionally also one `capture.safetensors`, and for now each
array also as text numbers (`attn.txt`, `logits.txt`), which X_eTaL
reads with `n_umbers []N_GET`. The format is in
[`docs/design.md`](docs/design.md).

```bash
just xetal                                           # X_eTaL at the pinned commit (bin/xetal)
just setup --model                                   # torch + TransformerLens
just capture --out runs/induction --length 50        # BOS + 50 random tokens, twice
just capture --out runs/hello --text "Hello world" --layers 0,5 --safetensors
```

`fixtures/gpt2-induction` is a small capture (GPT-2 Small, two layers,
17 positions) that the tests read. `just fixture` makes it again,
byte for byte.

## Drawing an attention head

`just heatmap` draws one head of a capture as an SVG heatmap, in
X_eTaL (`xetal/Heatmap`): a row per query token, a column per key
token, each cell the attention weight in whole percent, colored on
`[]N_GRID`'s heat scale, and the prompt's tokens on both axes. Layers
and heads are the model's numbers, from 0, so head 5.1 is layer 5,
head 1.

```bash
just heatmap fixtures/gpt2-induction 5 1 images/gpt2-head-5.1.svg
just heatmap fixtures/gpt2-induction 5 5 > head-5.5.svg
```

![GPT-2 Small head 5.1 on a repeated random sequence](images/gpt2-head-5.1.svg)

The prompt is a beginning-of-text token, then eight random tokens,
then the same eight again. On the first half head 5.1 rests on the
first token. On the second half each token looks at the token that
followed its earlier copy: the stripe below the diagonal, which is
what an induction head does. The values X_eTaL reads agree with
TransformerLens's own cache within 1e-5 relative (a test).

This is an observation of where the head looks. It is not evidence
that the head matters to the output; that takes the interventions
of the next studies.

## Scoring every head

`just scores` gives every head two scores, in X_eTaL
(`xetal/Scores`), from a capture of a repeated random-token prompt
with all layers. The **previous-token** score is a head's mean weight
from each position to the one before it. The **induction** score is
its mean weight from each token of the second copy to the token that
followed the same token in the first copy. It prints the leading
heads of each and, given a directory, draws both as layer x head
grids.

```bash
just scores fixtures/gpt2-induction-full
just scores fixtures/gpt2-induction-full images/gpt2-scores
```

```text
Head scores from attention patterns only: candidates, not causal evidence.
gpt2 at 607a30d783dfa663caf39e06633721c8d4cfcd7e, a beginning token then 16 random tokens, twice.

induction
5.5 95%
5.1 86%
6.9 85%
7.10 83%
7.2 72%
10.7 67%
5.0 56%
9.6 52%
10.1 50%
9.9 49%

previous token
4.11 100%
3.7 57%
2.2 51%
2.9 43%
3.2 43%
6.8 41%
7.0 39%
5.6 38%
3.8 37%
2.5 36%
```

![Induction score of every GPT-2 Small head](images/gpt2-scores/induction.svg)

![Previous-token score of every GPT-2 Small head](images/gpt2-scores/previous.svg)

The five leading induction heads, 5.5, 5.1, 6.9, 7.10 and 7.2, are
the GPT-2 Small induction heads known from the literature, and 4.11
is its known previous-token head. The scores agree with the same
scores computed from TransformerLens's cache within 1e-5 relative (a
test). `fixtures/gpt2-induction-full` is GPT-2 Small on a beginning
token then 16 random tokens twice, all 12 layers.

These scores are candidates: they say where heads look, not that the
output needs them. Whether it does is tested by switching heads off
and patching them, in the next studies.

## The model map

`just map` draws the whole model in one picture, in X_eTaL
(`xetal/Map`): a row per layer with the embedding at the bottom and
the unembedding at the top, a cell per attention head and one per
MLP, and the residual stream beside them. Each head is colored by its
scores: blue for induction, orange for previous token, deeper for
higher, gray when neither reaches 20%. Hovering a head shows its
numbers. MLPs have no score yet.

A circuit is drawn over the map from a file in
[`experiments/circuits/`](experiments/README.md): its heads and its
edges, each edge with the evidence it has reached. An edge ends at the
input of its receiver it enters, marked under the receiver: the query
(q) at the left of the cell's bottom, the key (k) in the middle, the
value (v) at the right. It is red when the sender pushes the receiver
toward the behavior and teal when it pushes it away. Hovering an edge
shows its basis.

| Line | Evidence |
| ---- | -------- |
| dashed | observed: an attention pattern or score only |
| solid | tested: an intervention moves the margin, against matched random controls |
| thick | confirmed: also on held-out prompts |

```bash
just map fixtures/gpt2-induction-full experiments/circuits/gpt2-induction.toml images/gpt2-model-map.svg
```

![The GPT-2 Small model map: heads colored by their scores, confirmed heads outlined, the induction circuit's confirmed edges thick](images/gpt2-model-map.svg)

Heads carry evidence too, drawn as their outline: dashed observed,
solid tested (beats random controls on the seeds used to find it),
thick confirmed (also on held-out seeds); hovering a head gives each
method's verdict. The circuit drawn has twelve confirmed heads: the
previous-token head 4.11, the induction heads 5.1, 5.5, 6.9, 7.2 and
7.10, and six the interventions found (7.6, 8.5, 9.9, 9.6, 10.1,
0.1). Its 22 edges are every edge between those heads that path
patching confirms (see the edge sections below): 4.11 into the
induction heads' keys, the induction heads into the queries of 7.6,
9.6, 9.9 and 10.1, and 0.1 into 6.9's query, all thick. Two are teal:
5.1 and 5.5 push 6.9's query away from its target.

### The circuit as a graph

On the map, 22 edges cross a grid of 144 heads. `just graph` draws the
circuit alone, in X_eTaL (`xetal/Graph`), with one panel for each input
an edge can enter: query, key and value. Each panel has a row for every
layer that holds a circuit head, with the first layer at the bottom,
so every edge runs upward from sender to receiver. Each head sits in
the column of its head number, as on the map. A head that no edge of
the panel touches is faded. Lines and colors mean what they mean on
the map. Hovering a head shows its role and evidence; hovering an edge
shows its basis.

```bash
just graph experiments/circuits/gpt2-induction.toml images/gpt2-circuit-graph.svg
```

![The induction circuit as a layered graph: 17 edges into queries, 5 into keys, none into values](images/gpt2-circuit-graph.svg)

The panels separate the circuit's two halves. The key panel holds the
previous-token half: 4.11 writes into the keys of all five induction
heads. The query panel holds everything downstream. The induction heads
feed the queries of 7.6, 9.6, 9.9 and 10.1, and 6.9 also reads 0.1, 5.1
and 5.5. Two smaller edges cross between the halves: 4.11 into 5.1's
query and 5.1 into 7.10's query. No confirmed edge enters a value.

## Testing heads by intervention

Attention patterns name candidates; interventions test them. The
experiment `experiments/induction.toml` pairs each repeated prompt with
a twin whose second copy is fresh tokens, and measures the logit
difference between the right next token and the twin's at each
position of the second copy (see
[`experiments/README.md`](experiments/README.md)). `just ablate`
switches off one head at a time; `just patch` copies one head's output
between the twins. `just effects`, in X_eTaL (`xetal/Effects`), reads
the runs, one per seed, and gives each head's mean effect and its
spread over the seeds, in percent.

```bash
just effects fixtures/gpt2-induction-ablation images/gpt2-effects
just effects fixtures/gpt2-induction-patch images/gpt2-effects
```

```text
zero ablation: percent of the clean logit difference lost, over 10 seeds; not yet compared with random controls.

7.6 15% +- 4
5.5 13% +- 4
1.3 12% +- 5
0.1 11% +- 5
0.10 10% +- 9
5.9 10% +- 3
5.1 10% +- 6
3.0 7% +- 4
0.9 7% +- 4
1.1 7% +- 3

mean ablation: percent of the clean logit difference lost, over 10 seeds; not yet compared with random controls.

5.1 22% +- 6
4.11 10% +- 3
7.6 9% +- 4
8.5 9% +- 2
5.5 6% +- 3
0.1 5% +- 3
6.9 5% +- 2
9.3 4% +- 1
7.11 4% +- 1
6.7 4% +- 2
```

```text
denoising: percent of the clean-twin gap restored, over 10 seeds; not yet compared with random controls.

6.9 15% +- 2
5.1 12% +- 2
7.2 12% +- 2
5.5 11% +- 2
7.10 8% +- 1
9.9 7% +- 1
9.6 7% +- 2
10.1 6% +- 1
0.1 5% +- 3
10.0 5% +- 1

noising: percent of the clean-twin gap destroyed, over 10 seeds; not yet compared with random controls.

5.1 25% +- 7
7.6 10% +- 4
8.5 9% +- 3
0.1 7% +- 3
5.5 6% +- 4
6.9 6% +- 3
9.3 5% +- 2
7.11 4% +- 2
6.7 4% +- 3
8.2 4% +- 2
```

![Denoising: the share of the gap each head's output restores](images/gpt2-effects/denoise.svg)

![Mean ablation: the share of the clean logit difference lost without each head](images/gpt2-effects/mean.svg)

Restoring one head's output into the twin brings back the most for
6.9, 5.1, 7.2, 5.5 and 7.10: the five induction heads the attention
scores named. Removing one head costs little except for 5.1: the heads
back each other up. 7.6 and 8.5 matter when removed but restore little
on their own. The next section says which of these effects beat
random controls.

## Which heads beat their controls

An effect counts only if chance cannot explain it. For each head,
`just controls` makes 20 changes to its output of the same size as the
real intervention's, in random directions. A head passes when its mean
effect is at least 5% and larger than every one of its controls'.
`just verdict`, in X_eTaL, lists the heads that pass:

```bash
just verdict fixtures/gpt2-induction-ablation fixtures/gpt2-induction-patch fixtures/gpt2-induction-controls images/gpt2-effects
```

```text
mean ablation: percent of the clean logit difference lost: 6 of 144 heads have an effect of at least 5% and beat all 20 of their random controls.

5.1 22% (controls up to 4%)
4.11 10% (controls up to 4%)
7.6 9% (controls up to 1%)
8.5 9% (controls up to 0%)
5.5 6% (controls up to 2%)
6.9 5% (controls up to 3%)

denoising: percent of the clean-twin gap restored: 9 of 144 heads have an effect of at least 5% and beat all 20 of their random controls.

6.9 15% (controls up to 1%)
5.1 12% (controls up to 1%)
7.2 12% (controls up to 0%)
5.5 11% (controls up to 1%)
7.10 8% (controls up to 1%)
9.9 7% (controls up to 0%)
9.6 7% (controls up to 0%)
10.1 6% (controls up to 0%)
0.1 5% (controls up to 2%)
```

![Denoising: the heads that beat their controls](images/gpt2-effects/passing-denoise.svg)

These heads are **tested** on the seeds used to find them; the next
section checks them on held-out seeds.

## Confirmed on held-out seeds

Heads that pass on the seeds used to find them are only **tested**. The
same experiment, controls and rule then run on ten held-out seeds that
played no part in choosing heads or the threshold; a head that passes
again is **confirmed**. `just confirm` takes the two sets of runs by
their common prefix:

```bash
just confirm fixtures/gpt2-induction fixtures/gpt2-induction-heldout images/gpt2-effects
```

```text
mean ablation: percent of the clean logit difference lost: 5 of the 6 heads that pass on the 10 finding seeds pass again on the 10 held-out seeds.

5.1 finding 22%, held-out 22%: confirmed
4.11 finding 10%, held-out 13%: confirmed
7.6 finding 9%, held-out 8%: confirmed
8.5 finding 9%, held-out 7%: confirmed
5.5 finding 6%, held-out 5%: confirmed
6.9 finding 5%, held-out 4%: tested only (fails on held-out seeds)

denoising: percent of the clean-twin gap restored: 9 of the 9 heads that pass on the 10 finding seeds pass again on the 10 held-out seeds.

6.9 finding 15%, held-out 15%: confirmed
5.1 finding 12%, held-out 13%: confirmed
7.2 finding 12%, held-out 12%: confirmed
5.5 finding 11%, held-out 12%: confirmed
7.10 finding 8%, held-out 8%: confirmed
9.9 finding 7%, held-out 7%: confirmed
9.6 finding 7%, held-out 6%: confirmed
10.1 finding 6%, held-out 6%: confirmed
0.1 finding 5%, held-out 6%: confirmed
```

![Denoising: the confirmed heads' effects on the held-out seeds](images/gpt2-effects/confirmed-denoise.svg)

So GPT-2 Small's output on repeated text needs 5.1, 4.11, 7.6, 8.5 and
5.5 (switching any of them off costs 5-22% of the logit difference,
far more than a random change of the same size), and restoring any of
the five induction heads, or 9.9, 9.6, 10.1 or 0.1, brings back 5-15%
of what the twin lost. Which head feeds which is the next section.

## Which edges beat their controls

An edge is one head's output reaching one later head's query, key or
value, or the final output (the logits). Path patching measures an
edge: on the twin, only that receiver gets the sender's clean output.
GPT-2 Small has 29,089 edges, so `just attribute` first estimates them
all at once (a gradient approximation, seconds per seed) and
`just choose` picks the 400 with the largest estimated changes, 200
into queries and keys (measured by the receiving head's attention
score at the induction target) and 200 into values and the logits
(measured by the logit difference). `just edgepatch` path-patches
those, each with 20 random changes of the same size, and
`just edge-verdict`, in X_eTaL, says which pass: an effect of at least
5% of the receiver's gap, larger in size than every control's (either
sign: a head can push another away). An edge whose receiver's gap is
not positive on every seed is not judged: a percent of a missing gap
means nothing.

```bash
just edge-verdict fixtures/gpt2-induction-edges images/gpt2-edges
```

```text
path patching of 400 edges over 10 seeds: 186 have an effect of at least 5% of their receiver's gap and beat all 20 of their random controls; 23 are not judged (their receiver's gap is not positive on every seed).

into queries and keys: 176 pass, the 15 largest shown
4.11 5.1.k +36% (controls up to 1%), attention score +5.34
4.11 6.9.k +40% (controls up to 1%), attention score +4.56
4.11 5.5.k +35% (controls up to 1%), attention score +3.78
4.7 5.1.k -18% (controls up to 1%), attention score -2.66
4.11 7.10.k +25% (controls up to 1%), attention score +2.64
5.6 6.9.k +23% (controls up to 1%), attention score +2.62
4.11 7.2.k +24% (controls up to 0%), attention score +2.19
6.6 7.1.q -41% (controls up to 1%), attention score -2.15
4.11 5.0.k +38% (controls up to 2%), attention score +2.06
4.7 6.9.k -17% (controls up to 0%), attention score -1.97
3.7 5.1.k +13% (controls up to 0%), attention score +1.94
5.5 7.1.q +37% (controls up to 1%), attention score +1.94
4.11 5.8.k +38% (controls up to 1%), attention score +1.87
4.7 5.5.k -16% (controls up to 1%), attention score -1.69
3.7 6.9.k +15% (controls up to 1%), attention score +1.67

into values and the logits: 10 pass
10.7 logits -10% (controls up to 1%), logit difference -1.37
7.2 logits +8% (controls up to 0%), logit difference +1.18
9.6 logits +8% (controls up to 0%), logit difference +1.09
9.9 logits +7% (controls up to 0%), logit difference +1.01
6.9 logits +7% (controls up to 0%), logit difference +0.97
7.10 logits +7% (controls up to 0%), logit difference +0.96
10.1 logits +6% (controls up to 0%), logit difference +0.87
10.0 logits +5% (controls up to 0%), logit difference +0.75
11.10 logits -5% (controls up to 0%), logit difference -0.73
10.6 logits +5% (controls up to 0%), logit difference +0.72
```

![Edges into keys that beat their controls](images/gpt2-edges/edges-k.svg)

So 4.11, the previous-token head, feeds the key of every induction
head (5.1, 5.5, 6.9, 7.2, 7.10, and 5.0, 5.8, 7.11, 8.1), restoring
17-45% of each one's attention score at the induction target, against
controls of 2% at most; 3.7, 5.6 and 2.2 add to it and 4.7 pushes
against it. The induction heads in turn feed the queries of later
heads (7.6, 9.9, 9.6 and 10.1 among them), and ten heads write directly
into the logits, 10.7 and 11.10 against the answer. These edges are
**tested** on the seeds used to choose them; the next section checks
them on held-out seeds.
What feeds 4.11 is not judged here: its score at the induction target
is not its job, and its gap changes sign between seeds. Heads in layer
3 have small gaps, so 1.8's edges into them show percents capped at
100; read those by their change in score.

## Edges confirmed on held-out seeds

The same 400 edges, chosen on the finding seeds, are path-patched with
their controls on the ten held-out seeds (`just edgepatch ... --seeds
heldout`), and an edge that passes again is **confirmed**:

```bash
just edge-confirm fixtures/gpt2-induction-edges fixtures/gpt2-induction-heldout-edges images/gpt2-edges
```

```text
181 of the 186 edges that pass on the 10 finding seeds pass again on the 10 held-out seeds.

into queries and keys: 174 of 176 confirmed, the 15 largest shown
4.11 5.1.k finding +36%, held-out +37%: confirmed
4.11 6.9.k finding +40%, held-out +41%: confirmed
4.11 5.5.k finding +35%, held-out +36%: confirmed
4.7 5.1.k finding -18%, held-out -20%: confirmed
4.11 7.10.k finding +25%, held-out +25%: confirmed
5.6 6.9.k finding +23%, held-out +26%: confirmed
4.11 7.2.k finding +24%, held-out +25%: confirmed
6.6 7.1.q finding -41%, held-out -41%: confirmed
4.11 5.0.k finding +38%, held-out +40%: confirmed
4.7 6.9.k finding -17%, held-out -19%: confirmed
3.7 5.1.k finding +13%, held-out +13%: confirmed
5.5 7.1.q finding +37%, held-out +41%: confirmed
4.11 5.8.k finding +38%, held-out +39%: confirmed
4.7 5.5.k finding -16%, held-out -16%: confirmed
3.7 6.9.k finding +15%, held-out +15%: confirmed

into values and the logits: 7 of 10 confirmed
10.7 logits finding -10%, held-out -9%: confirmed
7.2 logits finding +8%, held-out +8%: confirmed
9.6 logits finding +8%, held-out +7%: confirmed
9.9 logits finding +7%, held-out +7%: confirmed
6.9 logits finding +7%, held-out +6%: confirmed
7.10 logits finding +7%, held-out +7%: confirmed
10.1 logits finding +6%, held-out +6%: confirmed
10.0 logits finding +5%, held-out +5%: tested only
11.10 logits finding -5%, held-out -5%: tested only
10.6 logits finding +5%, held-out +5%: tested only
```

![Edges into keys confirmed on held-out seeds](images/gpt2-edges/confirmed-k.svg)

Nearly every edge holds, with held-out effects within a few points of
the finding ones. The five that do not: 1.8 into the queries of 3.3
and 3.7, whose gaps are tiny, and three heads' direct paths to the
logits that sit at the 5% floor (10.0, 10.6, 11.10). The circuit file
(`experiments/circuits/gpt2-induction.toml`) now carries every
confirmed edge between its heads, with the input it enters and its
basis, and the model map draws them thick.

## How much of the behavior the circuit keeps

Faithfulness asks whether the circuit is enough on its own. The clean
prompt is run with only the circuit kept: every other head writes its
mean output, and every path between circuit heads that is not one of
the circuit's 22 edges carries the sender's mean to that input only
(the embeddings and MLPs are always kept). What it keeps is its logit
difference above the empty model's (every head mean-ablated), in
percent of the whole model's. The same run measures other subgraphs:
the circuit's heads with every path among them, those heads with the
ten heads outside the circuit that have confirmed edges into it, the
model without the circuit, each head or edge removed, and 20 random
subgraphs of the same size, on the finding and the held-out seeds:

```bash
just faithful --experiment experiments/induction.toml --circuit experiments/circuits/gpt2-induction.toml \
  --also 1.0,2.2,2.9,3.0,3.3,3.7,4.7,5.6,6.6,6.7 --out runs/faithful
just faithfulness fixtures/gpt2-induction-faithfulness fixtures/gpt2-induction-heldout-faithfulness images/gpt2-faithfulness
```

```text
faithfulness on gpt2, 10 finding and 10 held-out seeds: the logit difference each subgraph keeps, in percent of the whole model's, both above the empty model's (every head mean-ablated).

model (every head): 100.0% finding, 100.0% held-out
circuit heads +outside (22 heads, every path): 51.9% finding, 51.8% held-out
circuit heads (12 heads, every path): 23.8% finding, 16.7% held-out
circuit (12 heads, 22 edges): 13.2% finding, 9.4% held-out
best of 20 random head sets (12 heads, every path): 2.4% finding, 1.5% held-out
best of 20 random subgraphs (12 heads, 22 edges): 1.7% finding, 1.4% held-out
model -circuit (the other heads): 20.9% finding, 19.8% held-out

the circuit beats every random subgraph: yes finding, yes held-out
its heads beat every random head set: yes finding, yes held-out
faithful (keeps at least 80%): no finding, no held-out
complete (the model without it keeps at most 20%): no finding, yes held-out

minimality: each part's share of what the circuit keeps (the percent lost without it); needed when at least 5% in size.

heads:
4.11: needed, 63.5% finding, 69.0% held-out (the model without it loses 10.3% finding, 12.8% held-out)
6.9: needed, 33.7% finding, 32.6% held-out (the model without it loses 5.2% finding, 4.2% held-out)
0.1: needed, 29.9% finding, 26.8% held-out (the model without it loses 5.6% finding, 6.3% held-out)
9.9: needed, 11.2% finding, 13.7% held-out (the model without it loses -0.8% finding, -0.7% held-out)
5.5: needed, 10.1% finding, 8.5% held-out (the model without it loses 5.7% finding, 5.0% held-out)
7.10: needed, 9.5% finding, 10.2% held-out (the model without it loses -1.2% finding, -1.7% held-out)
7.2: needed, 9.0% finding, 8.4% held-out (the model without it loses 1.6% finding, 2.1% held-out)
9.6: needed, 8.2% finding, 10.4% held-out (the model without it loses -0.2% finding, -0.3% held-out)
10.1: needed, 7.2% finding, 9.1% held-out (the model without it loses 1.0% finding, 1.1% held-out)
7.6: needed on the finding seeds only, 6.5% finding, 4.0% held-out (the model without it loses 9.1% finding, 8.3% held-out)
5.1: not needed, 0.2% finding, -0.9% held-out (the model without it loses 22.8% finding, 21.3% held-out)
8.5: not needed, 0.0% finding, -0.3% held-out (the model without it loses 8.8% finding, 7.3% held-out)

edges:
4.11 6.9.k: needed, 29.8% finding, 31.5% held-out
4.11 7.2.k: needed, 8.3% finding, 7.8% held-out
4.11 7.10.k: needed, 6.9% finding, 8.2% held-out
6.9 9.9.q: not needed, 4.6% finding, 4.1% held-out
5.5 9.9.q: not needed, 4.0% finding, 4.9% held-out
6.9 9.6.q: not needed, 3.7% finding, 4.1% held-out
4.11 5.5.k: not needed, 3.6% finding, 1.9% held-out
5.5 6.9.q: not needed, -3.5% finding, -1.3% held-out
0.1 6.9.q: not needed, 3.5% finding, 2.9% held-out
6.9 10.1.q: not needed, 3.0% finding, 2.6% held-out
5.1 6.9.q: not needed, -2.9% finding, -2.2% held-out
4.11 5.1.k: not needed, 2.7% finding, 1.8% held-out
5.5 9.6.q: not needed, 2.3% finding, 3.2% held-out
5.1 9.6.q: not needed, 1.3% finding, 1.0% held-out
6.9 7.6.q: not needed, 1.3% finding, 0.8% held-out
5.5 10.1.q: not needed, 1.2% finding, 1.2% held-out
5.1 9.9.q: not needed, 1.1% finding, 0.7% held-out
5.5 7.6.q: not needed, 0.9% finding, 0.2% held-out
5.1 7.10.q: not needed, 0.8% finding, 0.8% held-out
5.1 10.1.q: not needed, 0.7% finding, 0.6% held-out
5.1 7.6.q: not needed, 0.3% finding, 0.0% held-out
4.11 5.1.q: not needed, 0.0% finding, -0.4% held-out
```

![What each subgraph keeps](images/gpt2-faithfulness/kept.svg)

The circuit is real but not faithful: it keeps 13% of the behavior
(9% held-out) where random subgraphs of its size keep under 2%, and
the model without it still keeps about 20%. Most of the loss is not in
the choice of heads but in what the circuit leaves out: its heads with
every path among them keep 24% (17%), and adding the ten heads outside
it that feed it keeps 52% on both seed sets. Within the circuit,
4.11 matters most (64% of what it keeps), and its edge into 6.9's key
carries the largest share of any edge (30%); 5.1 and 8.5, which the
model needs (removing 5.1 from the model loses 23%), do nothing inside
the circuit, so what they feed is outside it.

![Each part's share of what the circuit keeps](images/gpt2-faithfulness/parts.svg)

## The circuit with the heads that feed it

A larger circuit, `experiments/circuits/gpt2-induction-extended.toml`:
the twelve heads with the ten heads outside them that have confirmed
edges into them, and every edge among all 22 that path patching
confirms (64). Path patching tested only 83 of the 648 possible edges
among these heads, those edge attribution ranked highest, so the file
lists no untested edge; the subgraph of the 22 heads with every path
among them includes them all. The same run on the finding and the
held-out seeds:

```bash
just faithful --experiment experiments/induction.toml --circuit experiments/circuits/gpt2-induction-extended.toml --out runs/faithful-extended
just faithfulness fixtures/gpt2-induction-extended-faithfulness fixtures/gpt2-induction-extended-heldout-faithfulness images/gpt2-faithfulness-extended
```

```text
faithfulness on gpt2, 10 finding and 10 held-out seeds: the logit difference each subgraph keeps, in percent of the whole model's, both above the empty model's (every head mean-ablated).

model (every head): 100.0% finding, 100.0% held-out
circuit heads (22 heads, every path): 51.9% finding, 51.8% held-out
circuit (22 heads, 64 edges): 16.0% finding, 15.2% held-out
best of 20 random head sets (22 heads, every path): 4.7% finding, 2.7% held-out
best of 20 random subgraphs (22 heads, 64 edges): 2.1% finding, 1.8% held-out
model -circuit (the other heads): 12.6% finding, 12.1% held-out

the circuit beats every random subgraph: yes finding, yes held-out
its heads beat every random head set: yes finding, yes held-out
faithful (keeps at least 80%): no finding, no held-out
complete (the model without it keeps at most 20%): yes finding, yes held-out

minimality: each part's share of what the circuit keeps (the percent lost without it); needed when at least 5% in size.

heads:
6.9: needed, 42.0% finding, 42.6% held-out (the model without it loses 5.2% finding, 4.2% held-out)
0.1: needed, 11.9% finding, 10.9% held-out (the model without it loses 5.6% finding, 6.3% held-out)
9.9: needed, 10.4% finding, 10.7% held-out (the model without it loses -0.8% finding, -0.7% held-out)
4.11: needed, 10.2% finding, 16.2% held-out (the model without it loses 10.3% finding, 12.8% held-out)
9.6: needed, 9.2% finding, 9.4% held-out (the model without it loses -0.2% finding, -0.3% held-out)
10.1: needed, 7.0% finding, 7.7% held-out (the model without it loses 1.0% finding, 1.1% held-out)
1.0: needed, -6.8% finding, -6.4% held-out (the model without it loses 0.4% finding, 0.4% held-out)
3.3: needed on the finding seeds only, -5.3% finding, -3.3% held-out (the model without it loses 0.9% finding, 0.9% held-out)
7.10: needed, 5.1% finding, 6.3% held-out (the model without it loses -1.2% finding, -1.7% held-out)
7.6: needed on the held-out seeds only, 5.0% finding, 5.3% held-out (the model without it loses 9.1% finding, 8.3% held-out)
7.2: not needed, 4.6% finding, 3.9% held-out (the model without it loses 1.6% finding, 2.1% held-out)
5.6: not needed, -3.9% finding, -0.5% held-out (the model without it loses -0.1% finding, -0.3% held-out)
5.1: needed on the held-out seeds only, 3.7% finding, 5.5% held-out (the model without it loses 22.8% finding, 21.3% held-out)
2.9: not needed, -3.2% finding, 1.5% held-out (the model without it loses 0.9% finding, -0.3% held-out)
6.6: not needed, -2.7% finding, -1.5% held-out (the model without it loses -5.2% finding, -4.6% held-out)
3.0: not needed, -2.6% finding, -3.2% held-out (the model without it loses 2.1% finding, 0.7% held-out)
2.2: not needed, -2.3% finding, -1.4% held-out (the model without it loses -0.1% finding, 0.1% held-out)
3.7: needed on the held-out seeds only, 1.6% finding, 6.7% held-out (the model without it loses 1.7% finding, 1.7% held-out)
6.7: not needed, -1.6% finding, -1.4% held-out (the model without it loses 4.3% finding, 3.9% held-out)
4.7: not needed, 0.9% finding, 2.3% held-out (the model without it loses -1.0% finding, -1.1% held-out)
8.5: not needed, -0.6% finding, -1.1% held-out (the model without it loses 8.8% finding, 7.3% held-out)
5.5: not needed, 0.6% finding, 1.7% held-out (the model without it loses 5.7% finding, 5.0% held-out)

edges:
4.11 6.9.k: needed, 26.6% finding, 28.1% held-out
3.7 6.9.k: needed, 14.2% finding, 14.1% held-out
2.2 6.9.k: needed, 12.9% finding, 13.9% held-out
5.6 6.9.k: needed, 10.7% finding, 13.8% held-out
3.3 6.9.k: needed, 8.4% finding, 7.6% held-out
1.0 6.9.k: needed, 7.8% finding, 7.2% held-out
2.9 6.9.k: needed, 7.5% finding, 8.1% held-out
0.1 6.9.q: needed, 6.6% finding, 5.6% held-out
5.5 6.9.q: needed, -6.6% finding, -5.1% held-out
3.0 6.9.q: not needed, 4.9% finding, 4.4% held-out
6.9 9.9.q: not needed, 4.7% finding, 4.9% held-out
5.5 9.9.q: not needed, 4.7% finding, 4.5% held-out
6.9 9.6.q: needed on the held-out seeds only, 4.5% finding, 5.1% held-out
4.11 7.2.k: not needed, 3.4% finding, 3.2% held-out
6.9 10.1.q: not needed, 3.4% finding, 3.6% held-out
4.11 7.10.k: not needed, 3.3% finding, 4.2% held-out
5.5 9.6.q: not needed, 3.3% finding, 3.6% held-out
4.11 5.1.k: not needed, 3.0% finding, 4.8% held-out
3.7 5.1.k: not needed, 2.1% finding, 2.7% held-out
3.7 7.2.k: not needed, 2.1% finding, 2.1% held-out
3.7 7.10.k: not needed, 2.1% finding, 2.4% held-out
2.2 7.10.k: not needed, 2.1% finding, 2.4% held-out
4.11 5.5.k: not needed, -2.0% finding, -0.6% held-out
2.2 5.1.k: not needed, 2.0% finding, 3.2% held-out
5.1 6.9.q: not needed, -1.9% finding, -1.4% held-out
6.9 7.6.q: not needed, 1.8% finding, 2.4% held-out
3.0 5.5.q: not needed, -1.8% finding, -1.5% held-out
5.5 7.6.q: not needed, 1.8% finding, 1.6% held-out
6.7 7.2.q: not needed, -1.8% finding, -1.1% held-out
4.7 6.9.k: not needed, 1.7% finding, 1.7% held-out
3.0 9.9.q: not needed, 1.6% finding, 1.1% held-out
5.5 10.1.q: not needed, 1.5% finding, 1.6% held-out
3.0 7.10.q: not needed, 1.5% finding, 1.8% held-out
6.7 7.10.q: not needed, -1.4% finding, -1.7% held-out
1.0 5.1.k: not needed, 1.3% finding, 2.1% held-out
5.1 9.6.q: not needed, 1.3% finding, 1.1% held-out
2.9 5.1.k: not needed, 1.2% finding, 1.8% held-out
5.6 7.10.k: not needed, 1.1% finding, 1.9% held-out
5.1 9.9.q: not needed, 1.1% finding, 0.7% held-out
3.0 7.2.q: not needed, 1.1% finding, 0.9% held-out
3.3 5.1.k: not needed, 1.1% finding, 2.2% held-out
4.11 5.1.q: not needed, 1.1% finding, 0.7% held-out
3.7 5.5.k: not needed, -1.0% finding, -0.1% held-out
5.6 7.2.k: not needed, 0.9% finding, 0.9% held-out
3.0 5.1.q: not needed, 0.8% finding, 1.1% held-out
3.3 5.5.k: not needed, -0.8% finding, -0.7% held-out
6.6 9.9.q: not needed, 0.8% finding, 0.7% held-out
5.1 10.1.q: not needed, 0.7% finding, 0.7% held-out
5.1 7.6.q: not needed, 0.7% finding, 0.3% held-out
6.6 7.2.q: not needed, 0.7% finding, 0.4% held-out
6.6 9.6.q: not needed, 0.6% finding, 0.4% held-out
2.2 5.5.k: not needed, -0.6% finding, -0.2% held-out
2.9 5.5.k: not needed, -0.5% finding, -0.4% held-out
6.6 7.6.q: not needed, -0.5% finding, -0.3% held-out
1.0 5.5.k: not needed, -0.5% finding, 0.5% held-out
5.1 7.10.q: not needed, 0.5% finding, 0.4% held-out
4.7 7.10.k: not needed, 0.4% finding, 0.4% held-out
5.5 6.6.q: not needed, -0.4% finding, -0.1% held-out
4.7 7.2.k: not needed, 0.3% finding, 0.2% held-out
6.6 10.1.q: not needed, 0.2% finding, 0.2% held-out
5.1 6.6.q: not needed, -0.2% finding, 0.2% held-out
4.7 5.5.k: not needed, 0.2% finding, 0.6% held-out
4.7 5.1.k: not needed, -0.2% finding, 0.0% held-out
6.6 7.10.q: not needed, 0.1% finding, 0.2% held-out
```

![What the larger circuit keeps](images/gpt2-faithfulness-extended/kept.svg)

With its 22 heads and 64 edges the circuit keeps 16% (15% held-out),
little more than the twelve heads' 13%, though random subgraphs of
its size keep at most 2%. The 22 heads with every path among them keep
52% on both seed sets, and the model without them keeps 12%, so the
larger circuit is complete but not faithful. Its confirmed edges keep
under a third of what its heads keep with every path: the rest runs
along paths path patching never tested (value inputs among them, and
the edges attribution ranked low). What even every path misses, about
half, lies in the other 122 heads and in what the MLPs make of them.
Inside the circuit, 6.9 carries 42% of what it keeps, and seven of the
eight heads feeding its key are each needed through that edge (4.11,
3.7, 2.2, 5.6, 3.3, 1.0 and 2.9; not 4.7).

## The live demo

`just pages` builds the site from the committed captures into
`work/site`: an introduction for a first-time reader (what a circuit
is, the task, how it is tested, how sure we are, what was found, with
a glossary), the model map (hover a head for its numbers), every
head's attention heatmap with a layer and head picker, the score
grids, and [`docs/eli5.md`](docs/eli5.md). Every picture is drawn by
X_eTaL, exactly as at the command line. A GitHub Actions workflow
(`.github/workflows/pages.yml`) builds and deploys it on each push to
main. `just screenshot` retakes the picture at the top of this README
with headless Chrome.

```bash
just pages                 # work/site; open work/site/index.html
just screenshot            # images/demo.png
```

## Status

Early: the adapter writes captures, X_eTaL reads and checks them
(`xetal/Capture`), draws any head as a heatmap (`xetal/Heatmap`),
scores every head (`xetal/Scores`), draws the model map with a
circuit over it (`xetal/Map`) and the circuit alone as a graph
(`xetal/Graph`, see [`xetal/README.md`](xetal/README.md)).
The [live demo](https://softwarewrighter.github.io/X_eTaL-circuits/)
shows all of it. Interventions (ablation and patching) are measured
and drawn, compared with random controls and confirmed on held-out
seeds, and the model map draws each head's evidence. Edges between
heads are path-patched against random controls and confirmed on
held-out seeds; the circuit's edges carry that evidence on the map.
The circuit alone is checked for faithfulness against random
subgraphs: it beats them, but keeps only 13% of the behavior; with
the ten heads that feed it and their confirmed edges, 16%.
[`docs/plan.md`](docs/plan.md).

## Documentation

- [`docs/eli5.md`](docs/eli5.md) -- the paper and this repository,
  explained simply
- [`docs/plan.md`](docs/plan.md) -- the roadmap, principles and open
  questions
- [`docs/reference.md`](docs/reference.md) -- the paper's method, the
  authors' code and the TransformerLens hooks for GPT-2 Small
- [`docs/design.md`](docs/design.md) -- the capture format, the rules
  and the decisions behind them
- `docs/xetal-*-asks.md` -- what this repository needs from its sibling
  repositories, one ledger each
- [`docs/research.txt`](docs/research.txt) -- the archived design
  conversation behind the project (not normative)

## Development

Development is test-driven and tracked with agentrail sagas; see
[`CLAUDE.md`](CLAUDE.md) (also `AGENTS.md`) for the agent workflow
and rules.

```bash
just setup                # adapter/.venv (uv), the adapter and its dev tools
just setup --model        # also torch and TransformerLens
just check                # adapter lint and tests, markdown checks
agentrail status          # current saga state
agentrail next            # the current step and its context
```

The model adapter is a Python package in `adapter/`, always run from
its own uv environment (`adapter/.venv`), never the system Python.

## The X_eTaL repositories

- [X_eTaL](https://github.com/softwarewrighter/X_eTaL) -- the
  language: a terse, statically typed, functional array language in
  plain ASCII, decorated typographically.
- [X_eTaL-libraries](https://github.com/softwarewrighter/X_eTaL-libraries)
  -- libraries written in X_eTaL itself.
- [X_eTaL-extensions](https://github.com/softwarewrighter/X_eTaL-extensions)
  -- small native Rust libraries used from X_eTaL like any other
  library.
- [X_eTaL-demos](https://github.com/softwarewrighter/X_eTaL-demos) --
  small programs worth watching.
- [X_eTaL-games](https://github.com/softwarewrighter/X_eTaL-games) --
  games and puzzles whose rules are array-shaped.

## Related Projects

- [in-context-learning-circuit](https://github.com/andrewgcodes/in-context-learning-circuit)
  -- the code and prompt batteries for arXiv:2611.05344.
- [TransformerLens](https://github.com/TransformerLensOrg/TransformerLens)
  -- hooks for capturing and patching transformer activations.
- [bdh](https://github.com/pathwaycom/bdh) -- the Baby Dragon
  Hatchling reference implementation.
- [sw-mlpl](https://github.com/sw-ml-study/sw-mlpl) -- Software
  Wrighter's Machine Learning Programming Language, a Rust array
  language inspired by APL, APL2, J, and BQN.

## Links

- Blog: [Software Wrighter Lab](https://software-wrighter-lab.github.io/)
- Discord: [Join the community](https://discord.com/invite/Ctzk5uHggZ)
- YouTube: [Software Wrighter](https://www.youtube.com/@SoftwareWrighter)

## Copyright

Copyright (c) 2026 Michael A Wright

## License

MIT. See [`LICENSE`](LICENSE) and [`COPYRIGHT`](COPYRIGHT).
