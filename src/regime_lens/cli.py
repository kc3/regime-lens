"""Command-line entry point for training, probing, steering, figures and run comparison."""

from __future__ import annotations

import argparse
from pathlib import Path


def _parse_overrides(items: list[str]) -> dict:
    import yaml

    out = {}
    for item in items:
        key, _, value = item.partition("=")
        out[key] = yaml.safe_load(value)
    return out


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="regime-lens")
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("train", "probe", "steer", "figures"):
        p = sub.add_parser(name)
        p.add_argument("--config", required=True)
        p.add_argument("--run", help="run directory (defaults to config output_dir)")
        p.add_argument("--out", default="report/figures", help="figures output directory")
        p.add_argument(
            "--set",
            nargs="*",
            default=[],
            metavar="KEY=VALUE",
            help="override config values, e.g. train.steps=500",
        )
    p = sub.add_parser("summarize", help="compare Phase 1 runs from their report directories")
    p.add_argument("--reports", nargs="+", required=True, help="directories with metrics JSON")
    p.add_argument("--out", required=True, help="output directory for the figure and JSON")
    p = sub.add_parser("seeds", help="variation of Phase 1 metrics across training seeds")
    p.add_argument("--report", default="report", help="report root directory")
    p.add_argument("--out", required=True, help="output directory for the figure and JSON")
    p = sub.add_parser("data", help="download the Phase 2 market series")
    p.add_argument("--spec", default="configs/phase2_data.yaml")
    p = sub.add_parser("baselines", help="fit the Phase 2 regime HMMs (no test-period data)")
    p.add_argument("--spec", default="configs/phase2_data.yaml")
    p.add_argument("--out", default="report/phase2_baselines")
    p = sub.add_parser("market-train", help="train every Phase 2 variant and seed of a config")
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p = sub.add_parser("market-evaluate", help="score the Phase 2 networks on one period")
    p.add_argument("--config", required=True)
    p.add_argument("--period", choices=("val", "test"), default="val")
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p = sub.add_parser("market-power", help="detectable gain of the Phase 2 headline tests")
    p.add_argument("--config", required=True)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE")
    p = sub.add_parser("market-summary", help="Phase 2 headline and Holm-adjusted secondary tests")
    p.add_argument("--main", default="runs/phase2_gpt", help="main architecture's run directory")
    p.add_argument("--other", default="runs/phase2_lstm")
    p.add_argument("--period", choices=("val", "test"), default="val")
    p.add_argument("--out", default="report/phase2")
    p = sub.add_parser("market-figures", help="Phase 2 figures from the committed results")
    p.add_argument("--report", default="report/phase2")
    p.add_argument("--out", default="report/figures/phase2")
    p.add_argument("--run", help="also export the US market's daily beliefs from this run")
    p = sub.add_parser("market-web", help="export daily regime beliefs for the page in web/")
    p.add_argument("--config", default="configs/phase2_gpt.yaml")
    p.add_argument("--report", default="report/phase2")
    p.add_argument("--out", default="web/data.js")
    args = parser.parse_args(argv)
    if args.cmd == "market-web":
        from regime_lens.web import export

        export(args.config, args.report, args.out)
        return
    if args.cmd == "market-figures":
        from regime_lens.market_figures import export_trajectories, make_all

        if args.run:
            export_trajectories(args.run, args.report)
        for path in make_all(args.report, args.out):
            print(path)
        return
    if args.cmd == "market-power":
        from regime_lens.evaluate_market import estimate_power

        estimate_power(args.config, _parse_overrides(args.set))
        return
    if args.cmd == "market-summary":
        from regime_lens.evaluate_market import summarize_market

        summarize_market(args.main, args.other, args.period, args.out)
        return
    if args.cmd == "market-evaluate":
        from regime_lens.evaluate_market import evaluate

        evaluate(args.config, args.period, _parse_overrides(args.set))
        return
    if args.cmd == "market-train":
        from regime_lens.train_market import run_market_training

        run_market_training(args.config, _parse_overrides(args.set))
        return
    if args.cmd == "data":
        from regime_lens.data.panel import load_spec
        from regime_lens.data.sources import download

        spec = load_spec(args.spec)
        download(spec["root"], spec["test_end"])
        return
    if args.cmd == "baselines":
        from regime_lens.baselines.fit import run_baselines
        from regime_lens.data.panel import load_spec

        run_baselines(load_spec(args.spec), args.out)
        return
    if args.cmd == "seeds":
        from regime_lens.seeds import analyse

        for path in analyse(args.report, args.out):
            print(path)
        return
    if args.cmd == "summarize":
        from regime_lens.summarize import summarize

        for path in summarize(args.reports, args.out):
            print(path)
        return
    overrides = _parse_overrides(args.set)

    if args.cmd == "train":
        from regime_lens.train import train

        if args.run:
            overrides["output_dir"] = args.run
        train(args.config, overrides)
    elif args.cmd == "probe":
        from regime_lens.probe import run_probe

        run_probe(args.config, args.run, overrides)
    elif args.cmd == "steer":
        from regime_lens.steer import run_steer

        run_steer(args.config, args.run, overrides)
    elif args.cmd == "figures":
        from regime_lens.config import load_config
        from regime_lens.figures import make_all

        run = args.run or load_config(args.config)["output_dir"]
        for p in make_all(Path(run), Path(args.out)):
            print(p)


if __name__ == "__main__":
    main()
