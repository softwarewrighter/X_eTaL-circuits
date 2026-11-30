"""Subgraphs of the model for faithfulness (docs/design.md, D24): no model needed."""

from pathlib import Path

import pytest

from circuits_adapter import graph, subgraph

ROOT = Path(__file__).resolve().parents[2]
CIRCUIT = ROOT / "experiments" / "circuits" / "gpt2-induction.toml"
H = subgraph.Head


def test_the_circuit_file_gives_its_heads_and_edges():
    c = subgraph.circuit(CIRCUIT, 12, 12)
    assert len(c.heads) == 12 and H(4, 11) in c.heads and H(0, 1) in c.heads
    assert len(c.edges) == 22
    assert subgraph.Edge(H(4, 11), H(5, 1), "k") in c.edges
    assert subgraph.Edge(H(4, 11), H(5, 1), "q") in c.edges
    assert subgraph.Edge(H(4, 11), H(5, 1), "v") not in c.edges


def bad(tmp_path, old, new) -> Path:
    p = tmp_path / "c.toml"
    p.write_text(CIRCUIT.read_text().replace(old, new, 1))
    return p


@pytest.mark.parametrize(
    "old,new,says",
    [
        ('"0.1 6.9"', '"0.1 6.10"', "not a circuit head"),
        ('"0.1 6.9"', '"6.9 0.1"', "later layer"),
        ('edge_inputs = [\n    "q",', 'edge_inputs = [\n    "x",', "q, k or v"),
        ('edge_inputs = [\n    "q", ', "edge_inputs = [\n    ", "one input per edge"),
        ('"10.1", "0.1"]', '"10.1", "0.12"]', "outside the model"),
    ],
)
def test_a_bad_circuit_is_refused(tmp_path, old, new, says):
    with pytest.raises(subgraph.SubgraphError, match=says):
        subgraph.circuit(bad(tmp_path, old, new), 12, 12)


def test_removed_paths_are_kept_heads_without_the_edge():
    c = subgraph.Subgraph(
        frozenset({H(1, 0), H(2, 0), H(3, 0)}),
        frozenset({subgraph.Edge(H(1, 0), H(3, 0), "k")}),
    )
    assert c.removed(H(3, 0), "k") == [H(2, 0)]
    assert c.removed(H(3, 0), "q") == [H(1, 0), H(2, 0)]
    assert c.removed(H(1, 0), "q") == []
    every = subgraph.Subgraph(c.heads, None)
    assert every.removed(H(3, 0), "q") == []


def test_random_subgraphs_match_the_circuits_size_and_input_kinds_and_are_seeded():
    c = subgraph.circuit(CIRCUIT, 12, 12)
    rs = subgraph.randoms(c, 20, 12, 12)
    assert len(rs) == 20 and rs == subgraph.randoms(c, 20, 12, 12)
    assert len({r.heads for r in rs}) == 20
    for r in rs:
        assert len(r.heads) == 12 and len(r.edges) == 22
        kinds = sorted(e.input for e in r.edges)
        assert kinds == sorted(e.input for e in c.edges)
        for e in r.edges:
            assert e.sender in r.heads and e.receiver in r.heads
            assert e.sender.layer < e.receiver.layer


def test_the_named_subgraphs_in_order():
    c = subgraph.circuit(CIRCUIT, 12, 12)
    also = (H(3, 7), H(4, 7))
    named = subgraph.named(c, 12, 12, also, k=3)
    names = [n for n, _ in named]
    assert names[:6] == [
        "model", "none", "circuit", "circuit heads", "circuit heads +outside", "model -circuit"
    ]  # fmt: skip
    assert names[6:8] == ["circuit -4.11", "model -4.11"]
    assert names[6 + 24] == "circuit -edge 0.1 6.9.q"
    assert names[-6:] == [
        "random 0", "random 1", "random 2", "random heads 0", "random heads 1", "random heads 2"
    ]  # fmt: skip
    assert len(names) == 6 + 24 + 22 + 6 == len(set(names))
    g = dict(named)
    assert len(g["model"].heads) == 144 and g["model"].edges is None
    assert g["none"].heads == frozenset()
    assert g["circuit heads"] == subgraph.Subgraph(c.heads, None)
    assert g["circuit heads +outside"] == subgraph.Subgraph(c.heads | set(also), None)
    assert len(g["model -circuit"].heads) == 132 and g["model -circuit"].edges is None
    assert H(4, 11) not in g["circuit -4.11"].heads
    assert all(H(4, 11) not in (e.sender, e.receiver) for e in g["circuit -4.11"].edges)
    assert len(g["model -4.11"].heads) == 143
    gone = g["circuit -edge 0.1 6.9.q"]
    assert gone.heads == c.heads and len(gone.edges) == 21
    assert g["random heads 1"] == subgraph.Subgraph(g["random 1"].heads, None)


def test_without_outside_heads_there_is_no_such_subgraph():
    c = subgraph.circuit(CIRCUIT, 12, 12)
    names = [n for n, _ in subgraph.named(c, 12, 12, (), k=1)]
    assert "circuit heads +outside" not in names and names[4] == "model -circuit"


def test_outside_heads_must_be_outside_the_circuit():
    c = subgraph.circuit(CIRCUIT, 12, 12)
    with pytest.raises(subgraph.SubgraphError, match="4.11 is a circuit head"):
        subgraph.named(c, 12, 12, (H(4, 11),), k=1)


def test_heads_are_parsed_from_text():
    assert subgraph.heads("3.7,4.7", 12, 12) == (H(3, 7), H(4, 7))
    assert subgraph.heads("", 12, 12) == ()
    with pytest.raises(subgraph.SubgraphError, match="outside the model"):
        subgraph.heads("3.12", 12, 12)


def test_edge_names_are_the_graphs():
    e = subgraph.Edge(H(4, 11), H(5, 1), "k")
    assert subgraph.edge_name(e) == "4.11 5.1.k"
    s, r = graph.edge(subgraph.edge_name(e), 12, 12)
    assert (s.layer, s.head, r.layer, r.head, r.input) == (4, 11, 5, 1, "k")


def test_the_random_subgraphs_are_recorded_as_text():
    pytest.importorskip("torch")
    from circuits_adapter import faithful

    c = subgraph.circuit(CIRCUIT, 12, 12)
    named = subgraph.named(c, 12, 12, k=2)
    info = faithful.random_info(named)
    assert len(info["random_heads"]) == 2 and len(info["random_edges"]) == 2
    g = dict(named)["random 1"]
    assert info["random_heads"][1].split() == [str(h) for h in sorted(g.heads)]
    assert len(info["random_edges"][1].split(", ")) == 22


@pytest.mark.parametrize(
    "name,seeds",
    [
        ("gpt2-induction-faithfulness", range(10)),
        ("gpt2-induction-heldout-faithfulness", range(100, 110)),
    ],
)
def test_the_fixtures_hold_every_named_subgraph_for_their_seeds(name, seeds):
    import tomllib

    from circuits_adapter import xta

    d = ROOT / "fixtures" / name
    assert sorted(p.name for p in d.iterdir()) == sorted(f"seed-{n}" for n in seeds)
    c = subgraph.circuit(CIRCUIT, 12, 12)
    for s in seeds:
        meta = tomllib.loads((d / f"seed-{s}" / "run.toml").read_text())
        also = subgraph.heads(",".join(meta["outside"]), 12, 12)
        named = subgraph.named(c, 12, 12, also)
        assert meta["subgraphs"] == [n for n, _ in named]
        assert meta["seed"] == [str(s)] and meta["circuit"] == [str(CIRCUIT.relative_to(ROOT))]
        rnd = [g for n, g in named if n.startswith("random ") and g.edges is not None]
        assert meta["random_heads"] == [" ".join(str(h) for h in sorted(g.heads)) for g in rnd]
        assert xta.read(d / f"seed-{s}" / "subgraph_ld.xta").shape == (len(named),)
