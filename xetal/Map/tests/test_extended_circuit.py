"""experiments/circuits/gpt2-induction-extended.toml is what the runs give: the
circuit's heads, then the heads outside it with confirmed edges into it (from the
edge runs), and every edge among all of them that passes on the finding seeds,
by the rules of docs/design.md (D23, D26), computed with numpy. The circuit's
heads keep their evidence; an outside head passes no head intervention alone
(D17) and takes the level of its edges, its basis naming them."""

import importlib.util
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
CIRCUITS = ROOT / "experiments" / "circuits"
CIRCUIT = CIRCUITS / "gpt2-induction.toml"
EXTENDED = CIRCUITS / "gpt2-induction-extended.toml"
HEAD_KEYS = ("heads", "roles", "head_evidence", "head_basis")
EDGE_KEYS = ("edges", "edge_inputs", "edge_signs", "evidence", "edge_basis")


def module(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).parent / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


EDGES = module("test_circuit_edges")
EVIDENCE = module("test_circuit_evidence")


def number(h: str) -> tuple[int, int]:
    return tuple(int(v) for v in h.split("."))


def outside(heads: list[str]) -> list[str]:
    """Heads outside the circuit with an edge into it confirmed on both seed sets."""
    edges, _, pf = EDGES.verdict(EDGES.F / "gpt2-induction-edges")
    _, _, ph = EDGES.verdict(EDGES.F / "gpt2-induction-heldout-edges")
    want = set()
    for i, e in enumerate(edges):
        s, r = e.split()
        if r != "logits" and s not in heads and r.rsplit(".", 1)[0] in heads and pf[i] and ph[i]:
            want.add(s)
    return sorted(want, key=number)


def load(path: Path) -> dict:
    return tomllib.loads(path.read_text())


def test_the_heads_are_the_circuits_then_those_feeding_it():
    c, x = load(CIRCUIT), load(EXTENDED)
    assert x["heads"] == c["heads"] + outside(c["heads"])
    assert len(x["heads"]) == 22


def test_the_edges_follow_from_the_edge_runs():
    x = load(EXTENDED)
    got = list(zip(*(x[k] for k in EDGE_KEYS), strict=True))
    assert got == EDGES.expected(x["heads"])
    assert len(got) == 64 and {e[3] for e in got} == {"confirmed"}


def test_it_holds_every_edge_of_the_circuit():
    c, x = load(CIRCUIT), load(EXTENDED)
    have = set(zip(*(x[k] for k in EDGE_KEYS), strict=True))
    assert set(zip(*(c[k] for k in EDGE_KEYS), strict=True)) <= have


def test_the_circuits_heads_keep_their_fields():
    c, x = load(CIRCUIT), load(EXTENDED)
    n = len(c["heads"])
    for k in HEAD_KEYS:
        assert x[k][:n] == c[k], k
        assert len(x[k]) == len(x["heads"]), k


def test_an_outside_heads_evidence_is_that_of_its_edges():
    c, x = load(CIRCUIT), load(EXTENDED)
    edges = list(zip(*(x[k] for k in EDGE_KEYS), strict=True))
    rows = zip(x["heads"], x["head_evidence"], x["head_basis"], strict=True)
    for head, ev, text in list(rows)[len(c["heads"]) :]:
        level, alone = EVIDENCE.basis(*number(head))
        assert level == 0, head
        mine = [e for e in edges if head in e[0].split()]
        levels = {e[3] for e in mine}
        assert ev == ("confirmed" if levels == {"confirmed"} else "tested"), head
        names = ", ".join(f"{e[0]}.{e[1]}" for e in mine)
        assert text == f"path patching: {ev} edges {names}; {alone}", head


def test_the_file_says_which_pairs_were_never_path_patched():
    text = EXTENDED.read_text()
    assert "565" in text and "never path-patched" in text
