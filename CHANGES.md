# Changes

Every commit, newest first, grouped by day in Pacific time, as
committed. Each line begins with the commit's time and a category
(`14:05` then `feat`, as below); `scripts/check-changes.py`, in the
gate, checks the form. The entries before 2026-12-02 were written from
the commit subjects.

Categories: `feat` new capability, `fix` a bug or wrong behavior,
`refactor` structure without behavior change, `test` tests only,
`build` build and tooling, `lib` an X_eTaL library or a change to one,
`docs` documentation, `plan` saga planning and reordering, `release`
milestone release, `chore` agentrail bookkeeping (step complete, saga
archive), `vendor` a move of a pinned commit (XETAL_COMMIT,
XETAL_ML_COMMIT).

## 2026-12-05

- 15:33 `chore` complete 001-icl-rust-workspace
- 15:14 `feat` icl/ Rust workspace (icl-core, icl-provider, icl-cli): the run record `icl-run-record-1` as JSONL (model digest, quantization, loaded context, backend and version, seed, sampling, exact request and response bodies, parsed reply with log-probabilities and cached tokens), refused without its metadata; a Provider trait with an Ollama HTTP provider over the OpenAI-compatible API and a fake for tests; `just icl-test`, `icl-send`, `icl-show`; `just check` runs the icl tests and `just warnings`; D40-D43 record what Ollama returns (log-probabilities on the chat endpoint only, the prompt cache moves them slightly)
- 15:11 `fix` scripts/check-warnings.sh failed on macOS bash 3.2 (`skip[@]: unbound variable` under `set -u`) once a Cargo workspace exists and scripts/check-warnings.skip does not; an empty skip list now expands to nothing
- 08:25 `plan` saga for the `icl` lane started on its own branch and worktree, steps from docs/plan.md

## 2026-12-04

- 18:10 `chore` archive Saga 3 (circuit-discovery), done; Saga 3b and Saga 4 start as parallel lanes
- 18:09 `plan` Saga 3b (circuit-completion, lane `completion`, D26-D39) and Saga 4 (icl-behavior, lane `icl`, D40-D59) planned step by step in docs/plan.md, to run in parallel on their own branches and worktrees; design.md reserves each lane's decision numbers

## 2026-12-02

- 18:55 `build` Rust pinned at 1.100.1 in rust-toolchain.toml (with rustfmt, clippy and the wasm32 target; the user, as in X_eTaL), so every machine and agent builds and lints with one version. `just warnings` (scripts/check-warnings.sh) runs the two never-deferred checks, a warning-free `cargo build --all-targets` and `cargo clippy --all-targets --all-features -- -D warnings`, in every Cargo workspace or those named; `just toolchain-bump [VERSION]` (scripts/toolchain-bump.sh) moves the pin after `rustup update` and runs the check. docs/toolchain.md says how; CLAUDE.md points to it. `just warnings` passes (the repository has no Cargo workspace of its own; the pin applies to the X_eTaL clone it builds under work/).
- 18:12 `docs` CLAUDE.md: no compiler or clippy warnings before any commit or push (the user): fast checks before a commit and slow ones nightly, a test failure may be fixed forward, but `cargo build --all-targets` with no warnings and `cargo clippy --all-targets --all-features -- -D warnings` in every Rust workspace a change touches are never deferred; a warning is fixed, never silenced, and a new Rust release's warnings are fixed first.
- 13:00 `build` CHANGES.md started from the history, in the common form; scripts/check-changes.py in `just check` and `just check-changes`; CLAUDE.md says so (the user: every repository keeps CHANGES.md the same way)
- 12:55 `docs` README links the Deep Learning blog series (the user)

## 2026-12-01

- 21:01 `chore` complete 008-circuit-graph-view, Saga 3 done
- 21:01 `feat` Circuit graph view: edge inputs and signs on the map, xetal/Graph draws the circuit per input

## 2026-11-30

- 10:42 `chore` remap 007-faithfulness to its rebased commit
- 10:28 `chore` complete 007-faithfulness
- 10:28 `feat` Faithfulness: the circuit alone against random subgraphs, finding and held-out seeds

## 2026-11-29

- 12:34 `chore` add and close 009-xetal-bump-bcdd353
- 12:34 `vendor` XETAL_ML_COMMIT moved to 39f9ebe
- 12:33 `vendor` XETAL_COMMIT moved to bcdd3530

## 2026-11-27

- 08:35 `chore` complete 006-heldout-edges
- 08:35 `feat` Edges confirmed on held-out seeds; the circuit's edges from the runs

## 2026-11-26

- 11:31 `chore` complete 005-edge-effects
- 11:31 `feat` Edge verdicts: chosen edges path-patched against random controls

## 2026-11-25

- 16:44 `chore` complete 004-edge-attribution
- 16:44 `feat` Edge attribution of every edge, and the edges chosen to path-patch

## 2026-11-24

- 22:11 `chore` complete 003-pages-intro
- 22:11 `feat` Live demo: an introduction and a glossary for a first-time reader
- 20:35 `chore` complete 002-path-patching
- 20:35 `feat` Path patching of every edge, with the twin and metric each receiver needs
- 19:58 `chore` complete 001-graph-model
- 19:58 `feat` The graph model: senders, receivers and edges named alike in Python and X_eTaL
- 19:40 `plan` Saga 2 archived; Saga 3 (circuit-discovery) started with seven steps
- 19:29 `chore` complete 007-circuit-evidence; Saga 2 done
- 19:29 `feat` Circuit evidence on the model map; Saga 2 done
- 19:17 `chore` complete 006-heldout-validation
- 19:17 `feat` Held-out validation: tested heads confirmed on ten unseen seeds
- 18:05 `chore` complete 005-random-controls
- 18:05 `feat` Matched random controls: which heads' effects beat chance
- 16:37 `chore` complete 004-effect-matrix
- 16:37 `lib` xetal/Effects: each head's intervention effects over seeds, ranked and drawn
- 15:33 `chore` complete 003-adapter-patch
- 15:33 `feat` Activation patching between the twins, per layer, head and position
- 13:00 `chore` complete 002-adapter-ablate
- 13:00 `feat` Head ablation: each head zero- and mean-ablated, the metric's drop per seed
- 09:27 `chore` complete 001-twin-prompt-spec
- 09:27 `feat` Twin prompts, the induction experiment file and the logit-difference baseline
- 08:15 `plan` Saga 1 archived; Saga 2 (causal-experiments) started with seven steps

## 2026-11-23

- 22:40 `chore` complete 011-pages; Saga 1 done
- 22:40 `feat` Live pages: the site built by X_eTaL from the committed captures, deployed by GitHub Actions
- 22:33 `chore` complete 010-model-map
- 22:33 `lib` xetal/Map: the model map, with a circuit drawn over it by its evidence
- 18:49 `chore` complete 009-induction-score
- 18:49 `lib` xetal/Scores: previous-token and induction scores of every head
- 18:15 `chore` complete 008-attention-heatmap
- 18:15 `lib` xetal/Heatmap: one attention head as an SVG heatmap, checked against TransformerLens

## 2026-11-21

- 07:35 `docs` docs/eli5.md: the paper and this repository in plain words; linked from the README
- 07:34 `docs` README: drop the link to X_eTaL's live demo; this repository has no site yet

## 2026-11-20

- 11:38 `chore` complete 007-xetal-load
- 11:38 `lib` xetal/Capture: read and check captures in X_eTaL

## 2026-11-18

- 19:39 `chore` complete 006-text-arrays
- 19:39 `feat` Text-numbers route for captures (D10); X_eTaL pinned
- 10:28 `plan` reserve 005-arrayfile-extension for X_eTaL-extensions (asks X1, X2)
- 10:28 `docs` Asks ledgers for sibling repositories; D8, D9
- 10:19 `chore` complete 004-adapter-capture
- 10:19 `feat` Adapter: capture GPT-2 attention to XTLARR01 + capture.toml; D7
- 10:09 `chore` complete 003-xetal-ingest
- 10:09 `docs` docs/design.md: capture format and decisions D1-D6
- 09:57 `chore` complete 002-reference-survey
- 09:57 `docs` docs/reference.md: paper method, authors' code, TransformerLens 4.x hooks

## 2026-11-17

- 21:00 `chore` complete 001-scaffold
- 21:00 `build` Scaffold: adapter uv package, justfile, checks, CLAUDE.md project rules
- 19:17 `build` Bootstrap: plan, README, license, agentrail saga attention-viewer
- 18:59 `chore` first commit
