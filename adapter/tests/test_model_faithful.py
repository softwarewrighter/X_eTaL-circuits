"""Subgraphs run on GPT-2 Small (needs the model extra and the weights; D24)."""

from pathlib import Path

import numpy as np
import pytest

from circuits_adapter import subgraph

pytestmark = pytest.mark.model

ROOT = Path(__file__).resolve().parents[2]
H = subgraph.Head


@pytest.fixture(scope="module")
def f():
    from circuits_adapter import ablate, experiment, faithful, model

    exp = experiment.load(ROOT / "experiments" / "induction.toml")
    m = model.load(exp.model, exp.revision)
    return faithful.Faithful(m, exp.length, 0, ablate.twin_means(m, exp))


def model_heads() -> frozenset:
    return subgraph.every_head(12, 12)


def test_the_whole_model_is_the_clean_run(f):
    from circuits_adapter import ablate

    clean = ablate.mean_ld(f.m, f.clean, f.clean, f.corrupt, f.length)
    assert f.ld(subgraph.Subgraph(model_heads(), None)) == pytest.approx(clean, abs=1e-5)


def test_removing_heads_is_mean_ablating_them(f):
    from circuits_adapter import ablate

    gone = [H(5, 1), H(4, 11)]
    hooks = [(ablate.z_name(h.layer), ablate.set_head(h.head, f.means[h.layer][:, h.head]))
             for h in gone]  # fmt: skip
    want = ablate.mean_ld(f.m, f.clean, f.clean, f.corrupt, f.length, hooks)
    got = f.ld(subgraph.Subgraph(model_heads() - set(gone), None))
    assert got == pytest.approx(want, abs=1e-5)
    every = [(ablate.z_name(la), ablate.set_head(h, f.means[la][:, h]))
             for la in range(12) for h in range(12)]  # fmt: skip
    want = ablate.mean_ld(f.m, f.clean, f.clean, f.corrupt, f.length, every)
    assert f.ld(subgraph.Subgraph(frozenset(), None)) == pytest.approx(want, abs=1e-5)


def test_removing_an_edge_gives_its_receiver_the_senders_mean(f):
    """The model with every path but 4.11 into 5.1's key equals the clean run with
    5.1's key computed from the residual stream minus 4.11's output above its mean."""
    import torch

    from circuits_adapter import ablate, graph, pathpatch

    heads = model_heads()
    cut = subgraph.Edge(H(4, 11), H(5, 1), "k")
    edges = frozenset(
        subgraph.Edge(s, r, k) for s in heads for r in heads for k in "qkv" if s.layer < r.layer
    ) - {cut}
    got = f.ld(subgraph.Subgraph(heads, edges))

    names = {ablate.z_name(4)}
    with torch.no_grad():
        _, c = f.m.bridge.run_with_cache(torch.tensor([f.clean]), names_filter=lambda h: h in names)
    dz = c[ablate.z_name(4)][0, :, 11] - f.means[4][:, 11]
    d = -(dz @ f.m.bridge.W_O[4, 11])
    p = pathpatch.Paths(f.m, f.length, 0)
    hooks = p.hooks([(graph.Receiver(5, 1, "k"), d[None])])
    want = ablate.mean_ld(f.m, f.clean, f.clean, f.corrupt, f.length, hooks)
    clean = ablate.mean_ld(f.m, f.clean, f.clean, f.corrupt, f.length)
    assert got == pytest.approx(want, abs=1e-4)
    assert abs(got - clean) > 1e-3


def test_same_seed_same_numbers_and_the_circuit_keeps_more_than_nothing(f):
    c = subgraph.circuit(ROOT / "experiments" / "circuits" / "gpt2-induction.toml", 12, 12)
    a, b = f.ld(c), f.ld(c)
    assert a == b
    assert a > f.ld(subgraph.Subgraph(frozenset(), None))
    assert np.isfinite(a)


def test_the_extended_circuits_committed_run_is_reproduced(f):
    import tomllib

    from circuits_adapter import xta

    path = ROOT / "experiments" / "circuits" / "gpt2-induction-extended.toml"
    run = ROOT / "fixtures" / "gpt2-induction-extended-faithfulness" / "seed-0"
    names = tomllib.loads((run / "run.toml").read_text())["subgraphs"]
    lds = xta.read(run / "subgraph_ld.xta")
    c = subgraph.circuit(path, 12, 12)
    for name, g in (("circuit", c), ("circuit heads", subgraph.Subgraph(c.heads, None))):
        assert f.ld(g) == pytest.approx(float(lds[names.index(name)]), abs=1e-5), name
