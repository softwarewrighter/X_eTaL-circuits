MLPs as graph nodes in the adapter, test-first.

- MLPs as senders in path patching and edge attribution (their output into later heads' q, k, v and the logits), as removable nodes in faithfulness (mean-ablated like heads).
- Checks against existing behavior: removing every MLP equals mean-ablating them; patching an MLP into every reader equals patching its output; heads-only results unchanged.
- Decision in design.md (D27 onward); docs.