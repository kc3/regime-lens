"""Command-line entry point: ``regime-lens {train,probe,steer,figures} --config CONFIG``."""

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
    args = parser.parse_args(argv)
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
