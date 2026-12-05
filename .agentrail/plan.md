# Saga 3b -- circuit-completion (lane `completion`)

Goal: close the faithfulness gap Saga 3 left (the induction circuit
keeps 13% / 9% held-out of the logit difference; its heads with the ten
outside heads that feed it, 52%). Find a subgraph of GPT-2 Small that
keeps at least 80% of the behavior, or show there is no compact one.
Same experiment, twins, metric, controls, 5% floor and seeds as Sagas 2
and 3 (D14-D18, D20-D24).

Runs in parallel with Saga 4 (lane `icl`) on branch
feat/circuit-completion in its own worktree. Decisions are numbered
D26-D39 only. Roadmap and outcomes: docs/plan.md. Rules: CLAUDE.md.

Steps: completion-stop-rule, mlp-nodes, mlp-edges, minimal-search,
completion-view.
