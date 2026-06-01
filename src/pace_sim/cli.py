from __future__ import annotations

import argparse
from pathlib import Path

from pace_sim.config import SimulationConfig
from pace_sim.metrics import summarize
from pace_sim.plotting import plot_metrics
from pace_sim.simulator import Simulator


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run anonymous PACE simulations.")
    parser.add_argument("--slots", type=int, default=SimulationConfig.slots)
    parser.add_argument("--users", type=int, default=SimulationConfig.users)
    parser.add_argument("--services", type=int, default=SimulationConfig.services)
    parser.add_argument("--links", type=int, default=SimulationConfig.links)
    parser.add_argument("--seed", type=int, default=SimulationConfig.seed)
    parser.add_argument(
        "--mechanisms",
        nargs="+",
        default=["pace", "oracle", "geo", "no_congestion"],
        help="Mechanisms to run: pace oracle geo no_congestion",
    )
    parser.add_argument("--output-dir", default="results")
    parser.add_argument("--no-plots", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    config = SimulationConfig(
        slots=args.slots,
        users=args.users,
        services=args.services,
        links=args.links,
        seed=args.seed,
    )

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    df = Simulator(config).run(args.mechanisms)
    summary = summarize(df)

    df.to_csv(output_dir / "slot_metrics.csv", index=False)
    summary.to_csv(output_dir / "summary.csv")
    if not args.no_plots:
        plot_metrics(df, output_dir / "metrics.png")

    print(summary.to_string())
    print(f"\nWrote results to: {output_dir.resolve()}")
