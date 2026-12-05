# Saga 4 -- icl-behavior (lane `icl`)

Goal: behavioral replication of the paper's few-shot classification
experiments through an OpenAI-compatible local API (Ollama,
llama-server), with no model internals. Conditions: baseline (six
demonstrations), label reversal, demonstration counts 0/1/2/4/6/12,
recency and order, unique labels, unfamiliar single-token labels, 3-6
classes. 50-100 held-out queries per condition, several seeds, balanced
labels. Measure accuracy, reversal consistency and log-probability
margins where available, with paired bootstrap confidence intervals.

Runs in parallel with Saga 3b (lane `completion`) on branch
feat/icl-behavior in its own worktree. Decisions are numbered D40-D59
only. The Rust workspace lives in icl/; no compiler or clippy warnings
ever (CLAUDE.md, docs/toolchain.md). Roadmap: docs/plan.md. Rules:
CLAUDE.md (margins over accuracy, exact prompts recorded, the subject
model never sees an agent's prompt).

Steps: rust-workspace, six-shot-baseline, label-reversal, margins,
conditions-sweep, statistics, icl-report, compare-models.
