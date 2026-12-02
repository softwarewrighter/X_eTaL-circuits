"""The Graph library (xetal/Graph/src/Graph.xtl) and scripts/graph.sh: a circuit
as a layered graph, a panel per input of the receiver (query, key, value)."""

import subprocess
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
XT = ROOT / "scripts" / "xt"
GRAPH = ROOT / "scripts" / "graph.sh"
LIVE = ROOT / "experiments" / "circuits" / "gpt2-induction.toml"
SRC = ROOT / "xetal" / "Graph" / "src" / "Graph.xtl"
SVG = "{http://www.w3.org/2000/svg}"
INK = {"+": "#be123c", "-": "#0d9488"}
WIDTH = {"observed": "1.5", "tested": "1.5", "confirmed": "3"}

pytestmark = pytest.mark.skipif(
    not (ROOT / "bin" / "xetal").exists(), reason="bin/xetal not built (just xetal)"
)


def run(circuit: Path) -> subprocess.CompletedProcess:
    src = f'"gr:" u_se< "Graph"\ngr:s_vg "{circuit}"'
    return subprocess.run([str(XT), "eval", "-e", src], cwd=ROOT, capture_output=True, text=True)


def draw(circuit: Path = LIVE) -> ET.Element:
    r = run(circuit)
    assert r.returncode == 0, r.stderr
    return ET.fromstring(r.stdout)


@pytest.fixture(scope="module")
def picture() -> ET.Element:
    return draw()


@pytest.fixture(scope="module")
def live() -> dict:
    return tomllib.loads(LIVE.read_text())


def by_class(root: ET.Element, cls: str) -> list[ET.Element]:
    return [e for e in root.iter() if e.get("class") == cls]


def panels(root: ET.Element) -> dict[str, ET.Element]:
    return {g.get("data-input"): g for g in by_class(root, "panel")}


def nodes(panel: ET.Element) -> dict[str, ET.Element]:
    return {g.get("data-head"): g for g in by_class(panel, "node")}


def box(g: ET.Element) -> tuple[float, ...]:
    r = g.find(f"{SVG}rect")
    return tuple(float(r.get(k)) for k in ("x", "y", "width", "height"))


def test_a_panel_per_input_holds_that_inputs_edges(picture, live):
    p = panels(picture)
    assert list(p) == ["q", "k", "v"]
    for kind, g in p.items():
        want = [e for e, k in zip(live["edges"], live["edge_inputs"], strict=True) if k == kind]
        got = [f"{e.get('data-from')} {e.get('data-to')}" for e in by_class(g, "edge")]
        assert got == want
        assert {e.get("data-input") for e in by_class(g, "edge")} <= {kind}
    words = " ".join(t.text or "" for t in picture.iter(f"{SVG}text"))
    assert "into the query: 17 edges" in words and "into the key: 5 edges" in words
    assert "into the value: no edges" in words and not nodes(p["v"])


def test_every_head_is_placed_by_layer_and_head_number(picture, live):
    for kind in ("q", "k"):
        n = nodes(panels(picture)[kind])
        assert list(n) == live["heads"]
        layers = sorted({int(h.split(".")[0]) for h in n})
        at = {h: box(g) for h, g in n.items()}
        for a, (xa, ya, _, _) in at.items():
            la, ha = (int(v) for v in a.split("."))
            for b, (xb, yb, _, _) in at.items():
                lb, hb = (int(v) for v in b.split("."))
                assert (ya > yb) == (layers.index(la) < layers.index(lb)), (a, b)
                assert (xa < xb) == (ha < hb), (a, b)
        labels = [t.text for t in by_class(panels(picture)[kind], "layer-label")]
        assert labels == [f"L{la}" for la in layers]


def test_each_edge_runs_from_its_senders_top_to_its_receivers_bottom(picture):
    for kind in ("q", "k"):
        g = panels(picture)[kind]
        n = {h: box(v) for h, v in nodes(g).items()}
        for e in by_class(g, "edge"):
            d = e.get("d").replace("M", "").replace("C", "").split()
            x, y, w, _ = n[e.get("data-from")]
            assert tuple(map(float, d[0:2])) == (x + w / 2, y)
            x, y, w, h = n[e.get("data-to")]
            assert tuple(map(float, d[6:8])) == (x + w / 2, y + h)


def test_edges_carry_their_sign_evidence_and_basis(picture, live):
    edges = [e for g in panels(picture).values() for e in by_class(g, "edge")]
    keys = ("edges", "edge_inputs", "edge_signs", "evidence", "edge_basis")
    rows = list(zip(*(live[k] for k in keys), strict=True))
    assert len(edges) == len(rows)
    for e in edges:
        name = f"{e.get('data-from')} {e.get('data-to')}"
        _, _, sign, ev, basis = next(r for r in rows if (r[0], r[1]) == (name, e.get("data-input")))
        assert (e.get("data-sign"), e.get("data-evidence")) == (sign, ev)
        assert e.get("stroke") == INK[sign] and e.get("stroke-width") == WIDTH[ev]
        assert basis in e.find(f"{SVG}title").text
    assert sorted(e.get("data-from") for e in edges if e.get("data-sign") == "-") == ["5.1", "5.5"]


def test_heads_no_edge_of_a_panel_touches_are_faded(picture, live):
    for kind in ("q", "k"):
        g = panels(picture)[kind]
        touched = {h for e in by_class(g, "edge") for h in (e.get("data-from"), e.get("data-to"))}
        faded = {h for h, n in nodes(g).items() if n.get("opacity") == "0.35"}
        assert faded == set(live["heads"]) - touched
    assert faded == {"0.1", "7.6", "8.5", "9.6", "9.9", "10.1"}


def test_hovering_a_head_shows_its_role_and_evidence(picture):
    title = nodes(panels(picture)["k"])["4.11"].find(f"{SVG}title").text
    assert title.startswith("head 4.11: previous token; confirmed (mean ablation confirmed")


def test_evidence_and_outlines_follow_the_levels(tmp_path):
    text = LIVE.read_text()
    old = '\nevidence = [\n    "confirmed", "confirmed",'
    assert old in text
    text = text.replace(old, '\nevidence = [\n    "observed", "tested",')
    text = text.replace('head_evidence = [\n    "confirmed",', 'head_evidence = [\n    "tested",')
    p = tmp_path / "c.toml"
    p.write_text(text)
    root = draw(p)
    first = by_class(panels(root)["q"], "edge")[0]  # 0.1 -> 6.9, the first edge
    assert (first.get("data-evidence"), first.get("stroke-dasharray")) == ("observed", "6 4")
    assert by_class(panels(root)["q"], "edge")[1].get("data-evidence") == "tested"  # 4.11 5.1.q
    r = nodes(panels(root)["k"])["4.11"].find(f"{SVG}rect")
    assert r.get("stroke-width") == "1.5"


@pytest.mark.parametrize(
    "old,new,says",
    [
        ('"0.1 6.9", "4.11 5.1"', '"0.2 6.9", "4.11 5.1"', "sender is not a circuit head"),
        ('"0.1 6.9", "4.11 5.1"', '"0.1 6.8", "4.11 5.1"', "receiver is not a circuit head"),
        ('"0.1 6.9", "4.11 5.1"', '"6.9 0.1", "4.11 5.1"', "later layer"),
        ('"0.1 6.9", "4.11 5.1"', '"0.1", "4.11 5.1"', 'not "layer.head layer.head"'),
        ('edge_inputs = [\n    "q",', 'edge_inputs = [\n    "x",', "is not q, k or v"),
        ('edge_signs = [\n    "+",', 'edge_signs = [\n    "0",', "is not + or -"),
        ('edge_signs = [\n    "+", ', "edge_signs = [\n    ", "one edge_signs per edge"),
        ('\nevidence = [\n    "confirmed",', '\nevidence = [\n    "proven",',
         "is not observed, tested or confirmed"),
        ('"10.1", "0.1"]', '"10.1", "0"]', 'is not "layer.head"'),
    ],
)  # fmt: skip
def test_a_bad_circuit_is_refused(tmp_path, old, new, says):
    text = LIVE.read_text()
    assert old in text
    p = tmp_path / "c.toml"
    p.write_text(text.replace(old, new, 1))
    r = run(p)
    assert r.returncode != 0 and "error[graph]" in r.stderr and says in r.stderr, r.stderr


def test_command_line_writes_the_graph_and_the_readme_image_is_current(tmp_path):
    out = tmp_path / "graph.svg"
    r = subprocess.run(
        [str(GRAPH), "experiments/circuits/gpt2-induction.toml", str(out)],
        cwd=ROOT, capture_output=True, text=True,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
    assert out.read_text() == (ROOT / "images" / "gpt2-circuit-graph.svg").read_text()
    readme = (ROOT / "README.md").read_text()
    line = "just graph experiments/circuits/gpt2-induction.toml images/gpt2-circuit-graph.svg"
    assert line in readme


def test_same_circuit_same_bytes():
    assert run(LIVE).stdout == run(LIVE).stdout


def test_doc_examples_pass():
    r = subprocess.run(
        [str(XT), "doc", "--test", str(SRC)], cwd=ROOT, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stdout + r.stderr


def test_export_types_are_pinned():
    r = subprocess.run([str(XT), "type", str(SRC)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    assert r.stdout == (Path(__file__).parent / "types.out").read_text()


def test_lint_is_clean():
    r = subprocess.run([str(XT), "lint", str(SRC)], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0 and r.stderr == "", r.stderr
