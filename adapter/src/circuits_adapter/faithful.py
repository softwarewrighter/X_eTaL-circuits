"""Faithfulness runs (docs/design.md, D24): the model run with only a subgraph kept.

On the clean prompt, a head outside the subgraph writes its mean output (its
hook_z set to the mean over the finding seeds' twins, D15). A kept head reads,
at each of its inputs (query, key, value), the residual stream minus, for each
kept sender whose path into that input is not an edge of the subgraph, that
sender's output above its mean ((z - mean) @ W_O): the input sees the sender as
if it were mean-ablated, and nothing else does. The metric is D14's mean logit
difference. One run per seed holds it for every named subgraph (subgraph.named).
"""

import numpy as np

from circuits_adapter import ablate, pathpatch, prompts, subgraph, twins

QKV = pathpatch.QKV


class Faithful:
    """One seed's clean prompt, run with subgraphs kept."""

    def __init__(self, m, length: int, seed: int, means: dict):
        self.m, self.length, self.seed, self.means = m, length, seed, means
        self.clean, self.corrupt = prompts.twins(seed, length, m.bos)
        twins.check(self.clean, self.corrupt, length)
        self.n_heads = m.bridge.cfg.n_heads

    def ld(self, g: subgraph.Subgraph) -> float:
        """The mean logit difference of the clean prompt with only g kept."""
        return ablate.mean_ld(self.m, self.clean, self.clean, self.corrupt, self.length,
                              self.hooks(g))  # fmt: skip

    def hooks(self, g: subgraph.Subgraph) -> list:
        store, resid, out = {}, {}, []
        for layer in range(self.m.n_layers):
            out += self._z(g, layer, store)
            out += self._inputs(g, layer, store, resid)
        return out

    def _z(self, g, layer: int, store: dict) -> list:
        heads = [subgraph.Head(layer, h) for h in range(self.n_heads)]
        gone = [h.head for h in heads if h not in g.heads]
        kept = [h.head for h in heads if h in g.heads] if g.edges is not None else []
        if not gone and not kept:
            return []
        mean, w_o = self.means[layer], self.m.bridge.W_O[layer]

        def hook(z, hook):
            for h in kept:
                store[subgraph.Head(layer, h)] = (z[0, :, h] - mean[:, h]) @ w_o[h]
            for h in gone:
                z[:, :, h, :] = mean[:, h]
            return z

        return [(ablate.z_name(layer), hook)]

    def _inputs(self, g, layer: int, store: dict, resid: dict) -> list:
        receivers = sorted(h for h in g.heads if h.layer == layer)
        out = []
        for kind in QKV:
            items = [(r.head, g.removed(r, kind)) for r in receivers]
            items = [(h, rem) for h, rem in items if rem]
            if items:
                out.append((f"blocks.{layer}.attn.hook_{kind}",
                            self._recompute(layer, kind, items, store, resid)))  # fmt: skip
        if out:
            out.insert(0, (f"blocks.{layer}.hook_resid_pre", pathpatch._keeper(resid, layer)))
        return out

    def _recompute(self, layer: int, kind: str, items: list, store: dict, resid: dict):
        b = self.m.bridge
        w, bias = (getattr(b, n)[layer] for n in QKV[kind])
        ln = b.blocks[layer].ln1._original_component

        def hook(x, hook):
            for h, removed in items:
                xr = resid[layer] - sum(store[s] for s in removed)
                x[:, :, h, :] = pathpatch.layer_norm(xr, ln) @ w[h] + bias[h]
            return x

        return hook


def random_info(named: list) -> dict:
    """The random subgraphs' heads and edges, one text each, for run.toml."""
    randoms = [g for n, g in named if n.startswith("random ") and g.edges is not None]
    return {
        "random_heads": [" ".join(str(h) for h in sorted(g.heads)) for g in randoms],
        "random_edges": [
            ", ".join(subgraph.edge_name(e) for e in sorted(g.edges)) for g in randoms
        ],
    }


def write(out, m, exp, seed: int, means: dict, circuit_path, named: list, also: tuple = ()):
    """A run directory with the mean logit difference of each named subgraph."""
    from circuits_adapter import model, run

    f = Faithful(m, exp.length, seed, means)
    lds = np.array([f.ld(g) for _, g in named])
    info = model.run_info(m, str(exp.path), seed, exp.length, f.clean, f.corrupt)
    info["intervention"] = ["subgraph-mean-ablation"]
    info["metric"] = ["mean logit difference of the clean prompt with only the subgraph kept"]
    info["mean_over"] = [f"twins of finding seeds {' '.join(map(str, exp.finding_seeds))}"]
    info["circuit"] = [str(circuit_path)]
    info["outside"] = [str(h) for h in also]
    info["subgraphs"] = [n for n, _ in named]
    info.update(random_info(named))
    return run.write(out, info, {"subgraph_ld": (("subgraph",), lds)})
