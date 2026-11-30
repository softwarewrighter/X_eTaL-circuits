"""Subgraphs of the model for faithfulness (docs/design.md, D24).

A subgraph keeps some heads and, among them, some edges: a kept head's output
reaching a kept head's query, key or value. Everything else is removed by mean
ablation (faithful): a head outside the subgraph writes its mean output, and a
path from a kept head into a kept head's input that is not an edge of the
subgraph carries the sender's mean output to that input only. The embeddings and
the MLPs are not graph nodes (D19) and are always kept; so is every kept head's
path to the MLPs and the logits. A subgraph whose edges are None keeps every
path among its heads.
"""

import tomllib
import zlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from circuits_adapter import graph


class SubgraphError(ValueError):
    """A circuit file whose heads or edges do not name a subgraph of the model."""


@dataclass(frozen=True, order=True)
class Head:
    layer: int
    head: int

    def __str__(self) -> str:
        return f"{self.layer}.{self.head}"


@dataclass(frozen=True, order=True)
class Edge:
    sender: Head
    receiver: Head
    input: str  # q, k or v


def edge_name(e: Edge) -> str:
    return f"{e.sender} {e.receiver}.{e.input}"


@dataclass(frozen=True)
class Subgraph:
    heads: frozenset
    edges: frozenset | None  # None: every path among the heads
    order: tuple = field(default=(), compare=False)  # heads in the circuit file's order
    edge_order: tuple = field(default=(), compare=False)

    def removed(self, receiver: Head, kind: str) -> list:
        """The kept heads whose path into receiver's kind input is not an edge, in order."""
        if self.edges is None:
            return []
        return sorted(
            h for h in self.heads
            if h.layer < receiver.layer and Edge(h, receiver, kind) not in self.edges
        )  # fmt: skip

    def without_head(self, h: Head) -> "Subgraph":
        edges = None if self.edges is None else frozenset(
            e for e in self.edges if h not in (e.sender, e.receiver)
        )  # fmt: skip
        return Subgraph(self.heads - {h}, edges)

    def without_edge(self, e: Edge) -> "Subgraph":
        return Subgraph(self.heads, self.edges - {e})


def _head(text: str, n_layers: int, n_heads: int) -> Head:
    try:
        s = graph.sender(text, n_layers, n_heads)
    except graph.GraphError as e:
        raise SubgraphError(str(e)) from None
    if s.layer < 0:
        raise SubgraphError(f"{text!r} is not a head")
    return Head(s.layer, s.head)


def _edge(text: str, kind: str, heads: frozenset, n_layers: int, n_heads: int) -> Edge:
    if kind not in graph.INPUTS:
        raise SubgraphError(f"edge {text!r}: input {kind!r} is not q, k or v")
    parts = text.split()
    if len(parts) != 2:
        raise SubgraphError(f'edge {text!r} is not "sender receiver"')
    s, r = (_head(p, n_layers, n_heads) for p in parts)
    for h in (s, r):
        if h not in heads:
            raise SubgraphError(f"edge {text!r}: {h} is not a circuit head")
    if r.layer <= s.layer:
        raise SubgraphError(f"edge {text!r}: the receiver is not in a later layer")
    return Edge(s, r, kind)


def circuit(path, n_layers: int, n_heads: int) -> Subgraph:
    """A circuit file's heads and edges (experiments/circuits/*.toml)."""
    t = tomllib.loads(Path(path).read_text())
    order = tuple(_head(h, n_layers, n_heads) for h in t["heads"])
    heads = frozenset(order)
    if len(t["edge_inputs"]) != len(t["edges"]):
        raise SubgraphError(f"{path}: one input per edge (edge_inputs)")
    pairs = zip(t["edges"], t["edge_inputs"], strict=True)
    edge_order = tuple(_edge(e, k, heads, n_layers, n_heads) for e, k in pairs)
    return Subgraph(heads, frozenset(edge_order), order, edge_order)


def every_head(n_layers: int, n_heads: int) -> frozenset:
    return frozenset(Head(la, h) for la in range(n_layers) for h in range(n_heads))


def _random(c: Subgraph, rng, n_layers: int, n_heads: int) -> Subgraph | None:
    pool = sorted(every_head(n_layers, n_heads))
    heads = [pool[i] for i in rng.choice(len(pool), len(c.heads), replace=False)]
    pairs = [(s, r) for s in sorted(heads) for r in sorted(heads) if s.layer < r.layer]
    edges = set()
    for kind in graph.INPUTS:
        n = sum(1 for e in c.edges if e.input == kind)
        if n > len(pairs):
            return None
        edges |= {Edge(*pairs[i], kind) for i in rng.choice(len(pairs), n, replace=False)}
    return Subgraph(frozenset(heads), frozenset(edges))


def randoms(c: Subgraph, k: int, n_layers: int, n_heads: int) -> list:
    """k random subgraphs with c's number of heads and of edges into each input kind,
    the edges among their own heads; random i is seeded by i alone."""
    out = []
    for i in range(k):
        r, attempt = None, 0
        while r is None:
            rng = np.random.default_rng(zlib.crc32(f"random {i} {attempt}".encode()))
            r, attempt = _random(c, rng, n_layers, n_heads), attempt + 1
        out.append(r)
    return out


def heads(text: str, n_layers: int, n_heads: int) -> tuple:
    """Heads from a comma list such as "3.7,4.7" (empty: none)."""
    return tuple(_head(h.strip(), n_layers, n_heads) for h in text.split(",") if h.strip())


def _with_heads(c: Subgraph, also: tuple, model: Subgraph) -> list:
    out = [("circuit", c), ("circuit heads", Subgraph(c.heads, None))]
    for h in also:
        if h in c.heads:
            raise SubgraphError(f"{h} is a circuit head, not outside it")
    if also:
        out.append(("circuit heads +outside", Subgraph(c.heads | set(also), None)))
    return out + [("model -circuit", Subgraph(model.heads - c.heads, None))]


def named(c: Subgraph, n_layers: int, n_heads: int, also: tuple = (), k: int = 20) -> list:
    """The subgraphs a faithfulness run measures, by name, in order; also: heads outside
    the circuit to try with it."""
    model = Subgraph(every_head(n_layers, n_heads), None)
    out = [("model", model), ("none", Subgraph(frozenset(), None))]
    out += _with_heads(c, also, model)
    for h in c.order:
        out += [(f"circuit -{h}", c.without_head(h)), (f"model -{h}", model.without_head(h))]
    out += [(f"circuit -edge {edge_name(e)}", c.without_edge(e)) for e in c.edge_order]
    rs = randoms(c, k, n_layers, n_heads)
    out += [(f"random {i}", r) for i, r in enumerate(rs)]
    out += [(f"random heads {i}", Subgraph(r.heads, None)) for i, r in enumerate(rs)]
    return out
