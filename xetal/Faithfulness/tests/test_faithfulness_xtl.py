"""The Faithfulness library (xetal/Faithfulness/src/Faithfulness.xtl) and scripts/faithfulness.sh.

Faithful runs (one per seed) read into X_eTaL: what each subgraph keeps, each
circuit head's and edge's share, the verdicts, a report and grids. Checked
against numpy on the committed fixtures (docs/design.md, D24).
"""

import importlib.util
import shutil
import subprocess
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from circuits_adapter import xta

ROOT = Path(__file__).resolve().parents[3]
XT = ROOT / "scripts" / "xt"
SCRIPT = ROOT / "scripts" / "faithfulness.sh"
SRC = ROOT / "xetal" / "Faithfulness" / "src" / "Faithfulness.xtl"
FOUND = ROOT / "fixtures" / "gpt2-induction-faithfulness"
HELD = ROOT / "fixtures" / "gpt2-induction-heldout-faithfulness"
CIRCUIT = ROOT / "experiments" / "circuits" / "gpt2-induction.toml"
EXT_FOUND = ROOT / "fixtures" / "gpt2-induction-extended-faithfulness"
EXT_HELD = ROOT / "fixtures" / "gpt2-induction-extended-heldout-faithfulness"
EXTENDED = ROOT / "experiments" / "circuits" / "gpt2-induction-extended.toml"
SVG = "{http://www.w3.org/2000/svg}"

pytestmark = pytest.mark.skipif(
    not (ROOT / "bin" / "xetal").exists(), reason="bin/xetal not built (just xetal)"
)


def seed_dirs(d: Path) -> list[Path]:
    return sorted(d.glob("seed-*"), key=lambda p: int(p.name.removeprefix("seed-")))


def runs(d: Path) -> str:
    return '"' + " ".join(str(p) for p in seed_dirs(d)) + '"'


BOTH = f"({runs(FOUND)}, {runs(HELD)})"


def run(body: str) -> subprocess.CompletedProcess:
    src = '"fa:" u_se< "Faithfulness"\n' + body
    return subprocess.run([str(XT), "eval", "-e", src], cwd=ROOT, capture_output=True, text=True)


def out(body: str) -> str:
    r = run(body)
    assert r.returncode == 0, r.stderr
    return r.stdout


def numbers(body: str) -> np.ndarray:
    return np.array(out(body).split(), dtype=np.float64)


class Numpy:
    """A set of runs, as the library defines it."""

    def __init__(self, d: Path):
        ds = seed_dirs(d)
        meta = tomllib.loads((ds[0] / "run.toml").read_text())
        self.names, self.outside = meta["subgraphs"], meta["outside"]
        ld = np.stack([xta.read(x / "subgraph_ld.xta") for x in ds]).astype(float)
        at = {n: i for i, n in enumerate(self.names)}
        z, m = ld[:, [at["none"]]], ld[:, [at["model"]]]
        self.kept = 100.0 * (ld - z) / (m - z)
        self.f = dict(zip(self.names, self.kept.mean(0), strict=True))
        c = self.f["circuit"]
        part = [n for n in self.names if n.startswith("circuit -")]
        self.edges = [n.removeprefix("circuit -edge ") for n in part if "-edge " in n]
        self.heads = [n.removeprefix("circuit -") for n in part if "-edge " not in n]
        self.shares = np.array([100 * (c - self.f[f"circuit -{h}"]) / c for h in self.heads])
        self.edge_shares = np.array(
            [100 * (c - self.f[f"circuit -edge {e}"]) / c for e in self.edges]
        )
        self.drops = np.array([100 - self.f[f"model -{h}"] for h in self.heads])
        k = len([n for n in self.names if n.startswith("random heads ")])
        self.randoms = np.array([self.f[f"random {i}"] for i in range(k)])
        self.random_heads = np.array([self.f[f"random heads {i}"] for i in range(k)])
        self.verdicts = [
            int(c > self.randoms.max()),
            int(self.f["circuit heads"] > self.random_heads.max()),
            int(c >= 80.0),
            int(self.f["model -circuit"] <= 20.0),
        ]


@pytest.fixture(scope="module")
def found():
    return Numpy(FOUND)


@pytest.fixture(scope="module")
def held():
    return Numpy(HELD)


def test_what_each_subgraph_keeps_equals_numpys(found):
    got = numbers(f"r_avel fa:k_ept {runs(FOUND)}").reshape(found.kept.shape)
    assert np.allclose(got, found.kept, rtol=1e-9, atol=1e-9)
    assert np.allclose(numbers(f"fa:f_aithful {runs(FOUND)}"), found.kept.mean(0), atol=1e-9)
    assert float(out(f'{runs(FOUND)} fa:o_f "circuit"')) == pytest.approx(found.f["circuit"])


def test_the_parts_are_the_circuit_files(found):
    c = tomllib.loads(CIRCUIT.read_text())
    joined = 'd_isclose \'{ a b -> e_nclose (d_isclose a) c_at "|" c_at d_isclose b } r_/ '
    assert out(joined + f"fa:h_eads {runs(FOUND)}").strip() == "|".join(c["heads"])
    edges = [f"{e}.{k}" for e, k in zip(c["edges"], c["edge_inputs"], strict=True)]
    assert found.edges == edges and found.heads == c["heads"]


def test_shares_drops_and_randoms_equal_numpys(found):
    for fn, want in (
        ("s_hares", found.shares),
        ("e_dgeShares", found.edge_shares),
        ("d_rops", found.drops),
        ("r_andoms", found.randoms),
        ("r_andomHeads", found.random_heads),
    ):
        assert np.allclose(numbers(f"fa:{fn} {runs(FOUND)}"), want, rtol=1e-9, atol=1e-9), fn


def test_the_verdicts_are_numpys(found, held):
    assert list(numbers(f"fa:v_erdicts {runs(FOUND)}").astype(int)) == found.verdicts
    assert list(numbers(f"fa:v_erdicts {runs(HELD)}").astype(int)) == held.verdicts
    assert found.verdicts[:3] == [1, 1, 0]


def pct(x: float) -> str:
    k = int(np.floor(0.5 + 10 * abs(x)))
    s = f"{k // 10}.{k % 10}%"
    return "-" + s if x < 0 and k > 0 else s


def need(x: float, y: float) -> str:
    a, b = abs(x) >= 5, abs(y) >= 5
    if a and b:
        return "needed"
    if a:
        return "needed on the finding seeds only"
    return "needed on the held-out seeds only" if b else "not needed"


def test_the_report(found, held):
    text = out(f"fa:r_eport {BOTH}")
    both = lambda n: f"{pct(found.f[n])} finding, {pct(held.f[n])} held-out"  # noqa: E731
    assert f"circuit (12 heads, 22 edges): {both('circuit')}\n" in text
    assert (
        f"circuit heads +outside (22 heads, every path): {both('circuit heads +outside')}" in text
    )
    assert f"model -circuit (the other heads): {both('model -circuit')}\n" in text
    best = f"{pct(found.randoms.max())} finding, {pct(held.randoms.max())} held-out"
    assert f"best of 20 random subgraphs (12 heads, 22 edges): {best}\n" in text
    assert "faithful (keeps at least 80%): no finding, no held-out\n" in text
    heads = text.split("\nheads:\n")[1].split("\n\nedges:\n")[0].splitlines()
    order = np.argsort(-np.abs(found.shares), kind="stable")
    for line, i in zip(heads, order, strict=True):
        x, y = found.shares[i], held.shares[i]
        a, b = found.drops[i], held.drops[i]
        assert line == (
            f"{found.heads[i]}: {need(x, y)}, {pct(x)} finding, {pct(y)} held-out "
            f"(the model without it loses {pct(a)} finding, {pct(b)} held-out)"
        )
    edges = [ln for ln in text.split("\n\nedges:\n")[1].splitlines() if ln]
    order = np.argsort(-np.abs(found.edge_shares), kind="stable")
    for line, i in zip(edges, order, strict=True):
        x, y = found.edge_shares[i], held.edge_shares[i]
        assert line == f"{found.edges[i]}: {need(x, y)}, {pct(x)} finding, {pct(y)} held-out"


def grid(svg: str) -> tuple[list[str], list[str], np.ndarray]:
    root = ET.fromstring(svg)
    rows = [t.text for t in root.find(f".//{SVG}g[@class='rows']")]
    cols = [t.text for t in root.find(f".//{SVG}g[@class='cols']")]
    cells = [int(t.text) for t in root.find(f".//{SVG}g[@class='cells']").iter(f"{SVG}text")]
    return rows, cols, np.array(cells).reshape(len(rows), len(cols))


def cells(*xs) -> np.ndarray:
    return np.clip(np.floor(0.5 + np.stack(xs, 1)).astype(int), -100, 100)


def test_the_kept_grid(found, held):
    rows, cols, got = grid(out(f"fa:s_vgKept {BOTH}"))
    names = ["model", "circuit heads +outside", "circuit heads", "circuit", "model -circuit"]
    assert rows == [*names, "best random head set", "best random subgraph"]
    assert cols == ["finding", "held-out"]
    col = lambda s: [s.f[n] for n in names] + [s.random_heads.max(), s.randoms.max()]  # noqa: E731
    assert np.array_equal(got, cells(col(found), col(held)))


def test_the_parts_grid(found, held):
    rows, cols, got = grid(out(f"fa:s_vgParts {BOTH}"))
    assert rows == found.heads + found.edges and cols == ["finding", "held-out"]
    want = cells(
        np.concatenate([found.shares, found.edge_shares]),
        np.concatenate([held.shares, held.edge_shares]),
    )
    assert np.array_equal(got, want)


def test_held_out_runs_must_be_other_seeds_of_the_same_subgraphs(tmp_path):
    r = run(f"fa:r_eport ({runs(FOUND)}, {runs(FOUND)})")
    assert r.returncode != 0 and "share a seed" in r.stderr
    for d in seed_dirs(HELD)[:2]:
        shutil.copytree(d, tmp_path / d.name)
    toml = tmp_path / "seed-101" / "run.toml"
    toml.write_text(toml.read_text().replace('"random 0"', '"random zero"', 1))
    r = run(f"fa:n_ames {runs(tmp_path)}")
    assert r.returncode != 0 and "different subgraphs" in r.stderr
    r = run(f"fa:r_eport ({runs(FOUND)}, {runs(tmp_path)})")
    assert r.returncode != 0 and "different subgraphs" in r.stderr


def test_the_outside_heads_are_those_with_confirmed_edges_into_the_circuit(found):
    spec = importlib.util.spec_from_file_location(
        "circuit_edges", ROOT / "xetal" / "Map" / "tests" / "test_circuit_edges.py"
    )
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    edges, _, pf = m.verdict(ROOT / "fixtures" / "gpt2-induction-edges")
    _, _, ph = m.verdict(ROOT / "fixtures" / "gpt2-induction-heldout-edges")
    heads = tomllib.loads(CIRCUIT.read_text())["heads"]
    want = set()
    for i, e in enumerate(edges):
        s, r = e.split()
        if r != "logits" and s not in heads and r.rsplit(".", 1)[0] in heads and pf[i] and ph[i]:
            want.add(s)
    assert found.outside == sorted(want, key=lambda h: tuple(map(int, h.split("."))))
    readme = readme_section().split("--also ", 1)[1].split()[0]
    assert readme.split(",") == found.outside


def test_command_line_prints_the_report_and_writes_grids(tmp_path):
    r = subprocess.run(
        [str(SCRIPT), str(FOUND), str(HELD), str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout.startswith("faithfulness on gpt2, 10 finding and 10 held-out seeds")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["kept.svg", "parts.svg"]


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


TITLE = "## How much of the behavior the circuit keeps"
EXT_TITLE = "## The circuit with the heads that feed it"


def readme_section(title: str = TITLE) -> str:
    text = (ROOT / "README.md").read_text()
    return text.split(title, 1)[1].split("\n## ", 1)[0]


@pytest.mark.parametrize("title", [TITLE, EXT_TITLE])
def test_readme_example_runs_and_matches(tmp_path, title):
    sec = readme_section(title)
    cmd = sec.split("```bash", 1)[1].split("```", 1)[0].strip().splitlines()[-1]
    assert cmd.startswith("just faithfulness ")
    shown = sec.split("```text\n", 1)[1].split("```", 1)[0]
    _, _, found_dir, held_dir, out_dir = cmd.split()
    r = subprocess.run(
        [str(SCRIPT), found_dir, held_dir, str(tmp_path)], cwd=ROOT, capture_output=True, text=True
    )
    assert r.returncode == 0, r.stderr
    assert r.stdout == shown, "the README's report is out of date"
    for name in ("kept.svg", "parts.svg"):
        assert (tmp_path / name).read_text() == (ROOT / out_dir / name).read_text(), name


@pytest.fixture(scope="module")
def ext_found():
    return Numpy(EXT_FOUND)


@pytest.fixture(scope="module")
def ext_held():
    return Numpy(EXT_HELD)


def test_the_extended_runs_are_the_extended_circuit_files(ext_found):
    c = tomllib.loads(EXTENDED.read_text())
    for d in (EXT_FOUND, EXT_HELD):
        for s in seed_dirs(d):
            meta = tomllib.loads((s / "run.toml").read_text())
            assert meta["circuit"] == ["experiments/circuits/gpt2-induction-extended.toml"]
            assert meta["outside"] == [] and meta["subgraphs"] == ext_found.names
    edges = [f"{e}.{k}" for e, k in zip(c["edges"], c["edge_inputs"], strict=True)]
    assert ext_found.heads == c["heads"] and ext_found.edges == edges
    assert [len(seed_dirs(d)) for d in (EXT_FOUND, EXT_HELD)] == [10, 10]


def test_the_extended_report_and_verdicts_are_numpys(ext_found, ext_held):
    both = f"({runs(EXT_FOUND)}, {runs(EXT_HELD)})"
    text = out(f"fa:r_eport {both}")
    pair = lambda a, b: f"{pct(a)} finding, {pct(b)} held-out"  # noqa: E731
    line = lambda n: pair(ext_found.f[n], ext_held.f[n])  # noqa: E731
    assert f"circuit (22 heads, 64 edges): {line('circuit')}\n" in text
    assert f"circuit heads (22 heads, every path): {line('circuit heads')}\n" in text
    assert "circuit heads +outside" not in text
    best = pair(ext_found.randoms.max(), ext_held.randoms.max())
    assert f"best of 20 random subgraphs (22 heads, 64 edges): {best}\n" in text
    yn = lambda v: "yes" if v else "no"  # noqa: E731
    for i, words in enumerate(("the circuit beats every random subgraph",
                               "its heads beat every random head set",
                               "faithful (keeps at least 80%)")):  # fmt: skip
        want = f"{words}: {yn(ext_found.verdicts[i])} finding, {yn(ext_held.verdicts[i])} held-out"
        assert want in text
    for d, s in ((EXT_FOUND, ext_found), (EXT_HELD, ext_held)):
        assert list(numbers(f"fa:v_erdicts {runs(d)}").astype(int)) == s.verdicts
