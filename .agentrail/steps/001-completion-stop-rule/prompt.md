The stop rule and the extended circuit, test-first.

- Before any new run, fix in docs/design.md (D26) the stopping rule and search plan for this saga: the 80% target, what counts as compact, when the search stops and what is reported if it fails.
- A second circuit file (experiments/circuits/gpt2-induction-extended.toml): the circuit plus the ten outside heads with confirmed edges into it (1.0, 2.2, 2.9, 3.0, 3.3, 3.7, 4.7, 5.6, 6.6, 6.7) and every confirmed edge among all those heads from the existing edge runs, checked against the runs by a test as gpt2-induction.toml is.
- Faithfulness of the extended circuit on the finding and held-out seeds (just faithful / just faithfulness), with fixtures; how much its edges and its heads with every path keep.
- README, pages and docs/plan.md progress.