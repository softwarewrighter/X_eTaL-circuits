"""Command-line entry point for the adapter."""

import argparse

from circuits_adapter import __version__


def _layers(text: str) -> list[int]:
    return [int(x) for x in text.split(",") if x.strip()]


def _capture_parser(sub) -> None:
    p = sub.add_parser("capture", help="run a prompt and write a capture directory")
    p.add_argument("--out", required=True, help="new directory for the capture")
    p.add_argument("--model", default="gpt2")
    p.add_argument("--revision", default=None, help="model revision (pinned default for gpt2)")
    p.add_argument("--device", default="cpu")
    p.add_argument("--seed", type=int, default=0)
    prompt = p.add_mutually_exclusive_group()
    prompt.add_argument("--text", default=None, help="a text prompt (BOS is prepended)")
    prompt.add_argument(
        "--length", type=int, default=50, help="repeated random tokens: length of one copy"
    )
    p.add_argument("--layers", type=_layers, default=None, help="comma list, default all")
    p.add_argument("--safetensors", action="store_true", help="also write capture.safetensors")


def _baseline_parser(sub) -> None:
    p = sub.add_parser("baseline", help="the experiment's metric on a clean prompt and its twin")
    p.add_argument("--experiment", required=True, help="an experiments/*.toml file")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out", required=True, help="new directory for the run")
    p.add_argument("--device", default="cpu")


def _ablate_parser(sub) -> None:
    p = sub.add_parser("ablate", help="each head zero- and mean-ablated: the metric's drop")
    p.add_argument("--experiment", required=True, help="an experiments/*.toml file")
    p.add_argument(
        "--seeds", default="finding", help="finding, heldout, or a comma list (default finding)"
    )
    p.add_argument("--out", required=True, help="new directory: one run per seed, seed-N")
    p.add_argument("--device", default="cpu")


def _patch_parser(sub) -> None:
    p = sub.add_parser("patch", help="activation patching between the twins, per seed")
    p.add_argument("--experiment", required=True, help="an experiments/*.toml file")
    p.add_argument(
        "--seeds", default="finding", help="finding, heldout, or a comma list (default finding)"
    )
    p.add_argument("--out", required=True, help="new directory: one run per seed, seed-N")
    p.add_argument("--device", default="cpu")


def _controls_parser(sub) -> None:
    p = sub.add_parser("controls", help="matched random controls of each head, per seed")
    p.add_argument("--experiment", required=True, help="an experiments/*.toml file")
    p.add_argument(
        "--seeds", default="finding", help="finding, heldout, or a comma list (default finding)"
    )
    p.add_argument("--out", required=True, help="new directory: one run per seed, seed-N")
    p.add_argument("--device", default="cpu")


def _pathpatch_parser(sub) -> None:
    p = sub.add_parser("pathpatch", help="path patching of every edge, per seed")
    p.add_argument("--experiment", required=True, help="an experiments/*.toml file")
    p.add_argument(
        "--seeds", default="finding", help="finding, heldout, or a comma list (default finding)"
    )
    p.add_argument("--out", required=True, help="new directory: one run per seed, seed-N")
    p.add_argument("--device", default="cpu")


def _attribute_parser(sub) -> None:
    p = sub.add_parser("attribute", help="edge attribution of every edge, per seed")
    p.add_argument("--experiment", required=True, help="an experiments/*.toml file")
    p.add_argument(
        "--seeds", default="finding", help="finding, heldout, or a comma list (default finding)"
    )
    p.add_argument("--out", required=True, help="new directory: one run per seed, seed-N")
    p.add_argument("--device", default="cpu")


def _choose_parser(sub) -> None:
    p = sub.add_parser("choose", help="the edges to path-patch, from attribution runs")
    p.add_argument("--edges", required=True, help="an experiments/*-edges.toml file")
    p.add_argument("--runs", required=True, help="attribution runs (seed-N directories)")


def _edgepatch_parser(sub) -> None:
    p = sub.add_parser("edgepatch", help="path patching of the chosen edges, with controls")
    p.add_argument("--edges", required=True, help="an experiments/*-edges.toml file")
    p.add_argument("--attribution", required=True, help="its attribution runs (just attribute)")
    p.add_argument(
        "--seeds", default="finding", help="finding, heldout, or a comma list (default finding)"
    )
    p.add_argument("--out", required=True, help="new directory: one run per seed, seed-N")
    p.add_argument("--device", default="cpu")


def _faithful_parser(sub) -> None:
    p = sub.add_parser("faithful", help="the metric with only a circuit (or other subgraphs) kept")
    p.add_argument("--experiment", required=True, help="an experiments/*.toml file")
    p.add_argument("--circuit", required=True, help="an experiments/circuits/*.toml file")
    p.add_argument("--also", default="", help="heads outside the circuit to try with it: 3.7,4.7")
    p.add_argument(
        "--seeds", default="finding", help="finding, heldout, or a comma list (default finding)"
    )
    p.add_argument("--out", required=True, help="new directory: one run per seed, seed-N")
    p.add_argument("--device", default="cpu")


def seeds_of(exp, text: str) -> tuple[int, ...]:
    """The seeds named on the command line: finding, heldout or a comma list."""
    named = {"finding": exp.finding_seeds, "heldout": exp.heldout_seeds}
    return named[text] if text in named else tuple(_layers(text))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="circuits-adapter",
        description="Run a model and export its internals for X_eTaL-circuits.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command")
    _capture_parser(sub)
    _baseline_parser(sub)
    _ablate_parser(sub)
    _patch_parser(sub)
    _controls_parser(sub)
    _pathpatch_parser(sub)
    _attribute_parser(sub)
    _choose_parser(sub)
    _edgepatch_parser(sub)
    _faithful_parser(sub)
    return parser


def run_capture(args) -> int:
    from circuits_adapter import capture, model, prompts

    m = model.load(args.model, args.revision, args.device)
    if args.text is not None:
        ids = model.encode(m, args.text)
    else:
        ids = prompts.repeated_random(args.seed, args.length, m.bos)
    c = model.capture(m, ids, args.seed, args.layers, prompt=args.text or "")
    print(capture.write(args.out, c, safetensors=args.safetensors))
    return 0


def run_baseline(args) -> int:
    from circuits_adapter import baseline, experiment, model

    exp = experiment.load(args.experiment)
    m = model.load(exp.model, exp.revision, args.device)
    print(baseline.write(args.out, m, exp, args.seed))
    return 0


def run_ablate(args) -> int:
    from pathlib import Path

    from circuits_adapter import ablate, experiment, model

    exp = experiment.load(args.experiment)
    m = model.load(exp.model, exp.revision, args.device)
    means = ablate.twin_means(m, exp)
    for seed in seeds_of(exp, args.seeds):
        print(ablate.write(Path(args.out) / f"seed-{seed}", m, exp, seed, means))
    return 0


def run_patch(args) -> int:
    from pathlib import Path

    from circuits_adapter import experiment, model, patch

    exp = experiment.load(args.experiment)
    m = model.load(exp.model, exp.revision, args.device)
    for seed in seeds_of(exp, args.seeds):
        print(patch.write(Path(args.out) / f"seed-{seed}", m, exp, seed))
    return 0


def run_controls(args) -> int:
    from pathlib import Path

    from circuits_adapter import ablate, controls, experiment, model

    exp = experiment.load(args.experiment)
    m = model.load(exp.model, exp.revision, args.device)
    means = ablate.twin_means(m, exp)
    for seed in seeds_of(exp, args.seeds):
        print(controls.write(Path(args.out) / f"seed-{seed}", m, exp, seed, means))
    return 0


def run_pathpatch(args) -> int:
    from pathlib import Path

    from circuits_adapter import experiment, model, pathpatch

    exp = experiment.load(args.experiment)
    m = model.load(exp.model, exp.revision, args.device)
    for seed in seeds_of(exp, args.seeds):
        print(pathpatch.write(Path(args.out) / f"seed-{seed}", m, exp, seed))
    return 0


def run_attribute(args) -> int:
    from pathlib import Path

    from circuits_adapter import attribution, experiment, model

    exp = experiment.load(args.experiment)
    m = model.load(exp.model, exp.revision, args.device)
    for seed in seeds_of(exp, args.seeds):
        print(attribution.write(Path(args.out) / f"seed-{seed}", m, exp, seed))
    return 0


def run_choose(args) -> int:
    from circuits_adapter import choose, edges, graph

    spec = edges.load(args.edges)
    senders, receivers, attr, gap = choose.read(args.runs)
    for s, r in choose.chosen(spec, senders, receivers, choose.change(attr, gap)):
        print(graph.name(s, r))
    return 0


def run_edgepatch(args) -> int:
    from pathlib import Path

    from circuits_adapter import choose, edgepatch, edges, model

    spec = edges.load(args.edges)
    senders, receivers, attr, gap = choose.read(args.attribution)
    chosen = choose.chosen(spec, senders, receivers, choose.change(attr, gap))
    exp = spec.base
    m = model.load(exp.model, exp.revision, args.device)
    shape = edges.SHAPE[exp.model]
    for seed in seeds_of(exp, args.seeds):
        out = Path(args.out) / f"seed-{seed}"
        print(edgepatch.write(out, m, exp, seed, chosen, shape, args.attribution))
    return 0


def run_faithful(args) -> int:
    from pathlib import Path

    from circuits_adapter import ablate, edges, experiment, faithful, model, subgraph

    exp = experiment.load(args.experiment)
    n_layers, n_heads = edges.SHAPE[exp.model]
    c = subgraph.circuit(args.circuit, n_layers, n_heads)
    also = subgraph.heads(args.also, n_layers, n_heads)
    named = subgraph.named(c, n_layers, n_heads, also)
    m = model.load(exp.model, exp.revision, args.device)
    means = ablate.twin_means(m, exp)
    for seed in seeds_of(exp, args.seeds):
        out = Path(args.out) / f"seed-{seed}"
        print(faithful.write(out, m, exp, seed, means, args.circuit, named, also))
    return 0


COMMANDS = {
    "capture": run_capture,
    "baseline": run_baseline,
    "ablate": run_ablate,
    "patch": run_patch,
    "controls": run_controls,
    "pathpatch": run_pathpatch,
    "attribute": run_attribute,
    "choose": run_choose,
    "edgepatch": run_edgepatch,
    "faithful": run_faithful,
}


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command in COMMANDS:
        return COMMANDS[args.command](args)
    parser.print_help()
    return 2
