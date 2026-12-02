"""The Map library (xetal/Map/src/Map.xtl) and scripts/map.sh: the model map.

One picture of the model: a row per layer (the first at the bottom), a cell per
head colored by its attention-pattern scores and an MLP cell, the residual
stream, and a circuit drawn over it with the evidence key.
"""

import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from circuits_adapter import xta

ROOT = Path(__file__).resolve().parents[3]
XT = ROOT / "scripts" / "xt"
MAP = ROOT / "scripts" / "map.sh"
FULL = ROOT / "fixtures" / "gpt2-induction-full"
LIVE = ROOT / "experiments" / "circuits" / "gpt2-induction.toml"
CIRCUIT = Path(__file__).parent / "circuit.toml"  # fixed: the tests edit its text
SRC = ROOT / "xetal" / "Map" / "src" / "Map.xtl"
SVG = "{http://www.w3.org/2000/svg}"
BLUE = np.array([59, 130, 246])
ORANGE = np.array([245, 158, 11])

pytestmark = pytest.mark.skipif(
    not (ROOT / "bin" / "xetal").exists(), reason="bin/xetal not built (just xetal)"
)


def run(body: str) -> subprocess.CompletedProcess:
    src = '"mp:" u_se< "Map"\n' + body
    return subprocess.run([str(XT), "eval", "-e", src], cwd=ROOT, capture_output=True, text=True)


def draw(circuit: Path = CIRCUIT, capture: Path = FULL) -> ET.Element:
    r = run(f'"{capture}" mp:s_vg "{circuit}"')
    assert r.returncode == 0, r.stderr
    return ET.fromstring(r.stdout)


@pytest.fixture(scope="module")
def picture() -> ET.Element:
    return draw()


def scores() -> tuple[np.ndarray, np.ndarray]:
    a = xta.read(FULL / "attn.xta").astype(np.float64)
    n = a.shape[-1]
    t = (n - 1) // 2
    i = np.arange(1, n)
    q = np.arange(t + 1, n)
    return a[:, :, i, i - 1].mean(-1), a[:, :, q, q - t + 1].mean(-1)


def color(prev: float, ind: float) -> str:
    s = max(prev, ind)
    if s < 0.2:
        return "#f3f4f6"
    hue = BLUE if ind >= prev else ORANGE
    rgb = np.floor(0.5 + 245 + s * (hue - 245)).astype(int)
    return "#" + "".join(f"{v:02x}" for v in rgb)


def by_class(root: ET.Element, cls: str) -> list[ET.Element]:
    return [e for e in root.iter() if e.get("class") == cls]


def test_a_cell_per_head_and_an_mlp_per_layer(picture):
    assert len(by_class(picture, "head")) == 144
    assert len(by_class(picture, "mlp")) == 12


def test_head_colors_come_from_the_scores(picture):
    prev, ind = scores()
    for g in by_class(picture, "head"):
        layer, head = (int(v) for v in g.get("id").removeprefix("head-").split("."))
        rect = g.find(f"{SVG}rect")
        assert rect.get("fill") == color(prev[layer, head], ind[layer, head]), g.get("id")


def test_hovering_a_head_shows_its_numbers(picture):
    g = next(g for g in by_class(picture, "head") if g.get("id") == "head-5.5")
    title = g.find(f"{SVG}title").text
    assert title.startswith("head 5.5: induction 95%, previous token ")
    mlp = by_class(picture, "mlp")[0].find(f"{SVG}title").text
    assert mlp == "MLP 0: no score yet"


def test_the_first_layer_is_at_the_bottom(picture):
    def y(layer: int) -> float:
        g = next(g for g in by_class(picture, "head") if g.get("id") == f"head-{layer}.0")
        return float(g.find(f"{SVG}rect").get("y"))

    assert y(0) > y(1) > y(11)


def edge_point(root: ET.Element, name: str, side: str) -> tuple[float, float]:
    """The middle of a head's top or bottom edge."""
    g = next(g for g in by_class(root, "head") if g.get("id") == f"head-{name}")
    r = g.find(f"{SVG}rect")
    y = float(r.get("y")) + (float(r.get("height")) if side == "bottom" else 0)
    return float(r.get("x")) + float(r.get("width")) / 2, y


def test_each_edge_runs_up_from_head_to_head_and_is_dashed_when_observed(picture):
    edges = by_class(picture, "edge")
    assert [(e.get("data-from"), e.get("data-to")) for e in edges] == [
        ("4.11", t) for t in ("5.1", "5.5", "6.9", "7.2", "7.10")
    ]
    for e in edges:
        d = e.get("d").replace("M", "").replace("Q", "").split()
        start, end = tuple(map(float, d[0:2])), tuple(map(float, d[4:6]))
        assert start == edge_point(picture, e.get("data-from"), "top")
        assert end == edge_point(picture, e.get("data-to"), "bottom")
        assert e.get("data-evidence") == "observed"
        assert e.get("stroke-dasharray") == "6 4"


def edited(tmp_path: Path, old: str, new: str) -> Path:
    p = tmp_path / "circuit.toml"
    p.write_text(CIRCUIT.read_text().replace(old, new))
    return p


def test_evidence_levels_change_the_line(tmp_path):
    levels = '["observed", "tested", "confirmed", "observed", "observed"]'
    root = draw(
        edited(tmp_path, '["observed", "observed", "observed", "observed", "observed"]', levels)
    )
    edges = by_class(root, "edge")
    assert [e.get("stroke-dasharray") for e in edges[:3]] == ["6 4", None, None]
    assert [e.get("stroke-width") for e in edges[:3]] == ["1.5", "1.5", "3"]


def port(root: ET.Element, name: str, kind: str) -> tuple[float, float]:
    """Where an input enters a head: its bottom, the query at a quarter of its width,
    the key at the middle, the value at three quarters."""
    g = next(g for g in by_class(root, "head") if g.get("id") == f"head-{name}")
    r = g.find(f"{SVG}rect")
    q = {"q": 1, "k": 2, "v": 3}[kind]
    return float(r.get("x")) + float(r.get("width")) * q / 4, float(r.get("y")) + float(
        r.get("height")
    )


def test_each_live_edge_ends_at_its_input_with_its_sign_and_basis():
    import tomllib

    c = tomllib.loads(LIVE.read_text())
    root = draw(LIVE)
    edges = by_class(root, "edge")
    for e, kind, sign, basis in zip(
        edges, c["edge_inputs"], c["edge_signs"], c["edge_basis"], strict=True
    ):
        d = e.get("d").replace("M", "").replace("Q", "").split()
        assert tuple(map(float, d[4:6])) == port(root, e.get("data-to"), kind)
        assert (e.get("data-input"), e.get("data-sign")) == (kind, sign)
        assert e.get("stroke") == ("#be123c" if sign == "+" else "#0d9488")
        assert e.get("marker-end") == ("url(#arrow)" if sign == "+" else "url(#arrow-neg)")
        title = e.find(f"{SVG}title").text
        assert basis in title and f"{e.get('data-from')} -> {e.get('data-to')}" in title
    assert [e.get("data-to") for e in edges if e.get("data-sign") == "-"] == ["6.9", "6.9"]
    two = [e for e in edges if (e.get("data-from"), e.get("data-to")) == ("4.11", "5.1")]
    assert [e.get("d") for e in two][0] != [e.get("d") for e in two][1]


def test_a_letter_marks_each_input_an_edge_enters():
    import tomllib

    c = tomllib.loads(LIVE.read_text())
    root = draw(LIVE)
    want = {(e.split()[1], k) for e, k in zip(c["edges"], c["edge_inputs"], strict=True)}
    letters = by_class(root, "port")
    assert len(letters) == len(want)
    got = set()
    for t in letters:
        x, y = float(t.get("x")), float(t.get("y"))
        head = next(
            g.get("id").removeprefix("head-")
            for g in by_class(root, "head")
            if abs(port(root, g.get("id").removeprefix("head-"), t.text)[0] - x) < 1e-9
            and 0 < port(root, g.get("id").removeprefix("head-"), t.text)[1] - y < 8
        )
        got.add((head, t.text))
    assert got == want


@pytest.mark.parametrize(
    "old,new,says",
    [
        ('"observed", "observed"]', '"observed", "guessed"]', "evidence"),
        ('"4.11 7.10"', '"4.11 12.0"', "not captured"),
        ('"4.11 7.10"', '"4.11 7.12"', "no head"),
        ('"4.11 7.10"', '"7.10 4.11"', "later layer"),
        ('edge_inputs = ["k", "k"', 'edge_inputs = ["k", "x"', "is not q, k or v"),
        ('edge_signs = ["+", "+"', 'edge_signs = ["+", "0"', "is not + or -"),
        ('edge_signs = ["+", ', "edge_signs = [", "one edge_signs per edge"),
        ('edge_inputs = ["k", ', "edge_inputs = [", "one edge_inputs per edge"),
        ('evidence = ["observed", ', "evidence = [", "one evidence level per edge"),
        (
            'head_evidence = [\n    "confirmed",',
            'head_evidence = [\n    "proven",',
            "head evidence",
        ),
        ('head_evidence = [\n    "confirmed", ', "head_evidence = [\n    ", "one head_evidence"),
        ('"10.1", "0.1"]', '"10.1", "12.1"]', "was not captured"),
    ],
)
def test_a_bad_circuit_is_refused(tmp_path, old, new, says):
    r = run(f'"{FULL}" mp:s_vg "{edited(tmp_path, old, new)}"')
    assert r.returncode != 0 and "error[map]" in r.stderr and says in r.stderr, r.stderr


def test_the_map_carries_both_keys_and_says_candidates(picture):
    text = " ".join(t.text or "" for t in picture.iter(f"{SVG}text"))
    for words in (
        "observed",
        "tested",
        "confirmed",
        "induction",
        "previous token",
        "candidates",
        "induction, GPT-2 Small",
        "embed",
        "unembed",
    ):
        assert words in text, words
    assert len(by_class(picture, "key-edge")) == 4
    assert "negative" in text and "q k v" in text


def test_circuit_heads_are_outlined_by_their_evidence(picture, tmp_path):
    outlines = by_class(picture, "head-evidence")
    assert [g.get("data-head") for g in outlines] == [
        "4.11", "5.1", "5.5", "6.9", "7.2", "7.10", "7.6", "8.5", "9.9", "9.6", "10.1", "0.1"
    ]  # fmt: skip
    assert {g.get("data-evidence") for g in outlines} == {"confirmed"}
    assert {g.find(f"{SVG}rect").get("stroke-width") for g in outlines} == {"3.5"}
    title = next(g for g in outlines if g.get("data-head") == "6.9").find(f"{SVG}title").text
    assert title.startswith("head 6.9: confirmed (mean ablation tested only")
    levels = '"tested", "observed", "confirmed",'
    root = draw(edited(tmp_path, '"confirmed", "confirmed", "confirmed",', levels))
    rects = [g.find(f"{SVG}rect") for g in by_class(root, "head-evidence")[:3]]
    assert [(r.get("stroke-width"), r.get("stroke-dasharray")) for r in rects] == [
        ("1.5", None), ("1.5", "4 3"), ("3.5", None)
    ]  # fmt: skip
    assert len(by_class(picture, "key-head")) == 3


def test_the_residual_stream_and_layer_labels(picture):
    assert len(by_class(picture, "residual")) == 1
    labels = [t.text for t in by_class(picture, "layer-label")]
    assert labels == [f"L{n}" for n in range(12)]


def test_command_line_writes_the_map_and_the_readme_image_is_current(tmp_path):
    out = tmp_path / "map.svg"
    r = subprocess.run(
        [
            str(MAP),
            "fixtures/gpt2-induction-full",
            "experiments/circuits/gpt2-induction.toml",
            str(out),
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert out.read_text() == (ROOT / "images" / "gpt2-model-map.svg").read_text()
    readme = (ROOT / "README.md").read_text()
    assert (
        "just map fixtures/gpt2-induction-full experiments/circuits/gpt2-induction.toml "
        "images/gpt2-model-map.svg"
    ) in readme


def test_the_live_circuits_edges_are_drawn_with_their_evidence():
    import tomllib

    c = tomllib.loads(LIVE.read_text())
    edges = by_class(draw(LIVE), "edge")
    assert [f"{e.get('data-from')} {e.get('data-to')}" for e in edges] == c["edges"]
    assert [e.get("data-evidence") for e in edges] == c["evidence"]
    assert {e.get("stroke-width") for e in edges} == {"3"}


def test_same_inputs_same_bytes():
    a = run(f'"{FULL}" mp:s_vg "{CIRCUIT}"').stdout
    assert a == run(f'"{FULL}" mp:s_vg "{CIRCUIT}"').stdout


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
