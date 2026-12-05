"""CLI entrypoint for running MarketGuard replays and in/out-of-sample simulations."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from marketguard.config import MarketGuardConfig, SimulationConfig, configure_logging
from marketguard.market_data import load_market_snapshots
from marketguard.metrics import SIMULATION_ASSUMPTIONS, export_run_artifacts
from marketguard.simulator import (
    SCENARIO_NAMES,
    MarketSimulator,
    ScenarioParameters,
    SimulationResult,
    generate_synthetic_scenario,
)

logger = logging.getLogger("marketguard.main")


def build_parser() -> argparse.ArgumentParser:
    """Create CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="marketguard",
        description="MarketGuard: Automated Adversarial Market-Making Agent",
    )
    parser.add_argument(
        "--mode",
        choices=("all", "replay", "scenarios", "out_of_sample"),
        default="all",
        help="Execution mode: replay, in-sample scenarios, out_of_sample, or all.",
    )
    parser.add_argument(
        "--data",
        default="data/sample_market.json",
        help="Path to JSON market snapshot file for replay mode.",
    )
    parser.add_argument(
        "--output-dir",
        default="artifacts",
        help="Directory to write summary.json, simulation_assumptions.json, and trace CSVs.",
    )
    parser.add_argument(
        "--ticks",
        type=int,
        default=None,
        help="Override number of ticks for synthetic scenarios.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Override base RNG seed for synthetic scenarios.",
    )
    parser.add_argument(
        "--json-logs",
        action="store_true",
        help="Emit structured JSON log lines.",
    )
    return parser


def format_summary_table(results: list[SimulationResult]) -> str:
    """Render an aligned empirical summary table with full execution & risk metrics."""
    header = (
        f"{'Scenario':<30} {'Split':<11} {'NetPnL':>8} {'GrossPnL':>9} "
        f"{'SprdCap':>8} {'AdvCost':>8} {'FillRt':>7} {'MaxDD':>7} "
        f"{'MaxInv':>7} {'Ords':>5} {'Canc':>5}"
    )
    divider = "-" * len(header)
    lines = [header, divider]
    for res in results:
        m = res.metrics
        lines.append(
            f"{m.scenario_name:<30} {m.split:<11} {m.total_pnl:>8.2f} {m.gross_pnl:>9.2f} "
            f"{m.spread_capture:>8.2f} {m.adverse_selection_cost:>8.2f} "
            f"{m.fill_rate:>7.2%} {m.max_drawdown:>7.2f} "
            f"{m.max_abs_inventory:>7.1f} {m.orders_placed:>5d} {m.orders_cancelled:>5d}"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run MarketGuard CLI evaluation and export artifacts."""
    args = build_parser().parse_args(argv)
    base_cfg = MarketGuardConfig()
    sim_cfg = SimulationConfig(
        default_ticks=args.ticks if args.ticks is not None else base_cfg.simulation.default_ticks,
        seed=args.seed if args.seed is not None else base_cfg.simulation.seed,
        maker_fee_bps=base_cfg.simulation.maker_fee_bps,
        taker_fee_bps=base_cfg.simulation.taker_fee_bps,
        tick_size=base_cfg.simulation.tick_size,
        lot_size=base_cfg.simulation.lot_size,
        initial_mid_price=base_cfg.simulation.initial_mid_price,
    )
    config = MarketGuardConfig(
        market_data=base_cfg.market_data,
        fair_value=base_cfg.fair_value,
        toxicity=base_cfg.toxicity,
        quoting=base_cfg.quoting,
        risk=base_cfg.risk,
        simulation=sim_cfg,
        log_level=base_cfg.log_level,
        json_logs=args.json_logs,
    )
    configure_logging(level=config.log_level, json_format=config.json_logs)

    simulator = MarketSimulator(config)
    results: list[SimulationResult] = []

    if args.mode in ("all", "replay"):
        snapshots = load_market_snapshots(Path(args.data))
        results.append(simulator.run("sample_replay", snapshots, split="replay"))

    if args.mode in ("all", "scenarios"):
        for idx, scenario_name in enumerate(SCENARIO_NAMES):
            scenario_seed = config.simulation.seed + idx * 101
            snapshots = generate_synthetic_scenario(
                scenario_name=scenario_name,
                config=config,
                num_ticks=config.simulation.default_ticks,
                seed=scenario_seed,
            )
            results.append(simulator.run(scenario_name, snapshots, split="in_sample"))

    if args.mode in ("all", "out_of_sample"):
        oos_params = ScenarioParameters(
            initial_mid=115.0,
            volatility_scale=1.15,
            trade_intensity_scale=1.2,
            depth_scale=0.85,
        )
        for idx, scenario_name in enumerate(SCENARIO_NAMES):
            oos_seed = config.simulation.seed + 5000 + idx * 137
            snapshots = generate_synthetic_scenario(
                scenario_name=scenario_name,
                config=config,
                num_ticks=config.simulation.default_ticks,
                seed=oos_seed,
                params=oos_params,
            )
            results.append(simulator.run(scenario_name, snapshots, split="out_sample"))

    out_dir = export_run_artifacts(results, args.output_dir)
    print("\nMarketGuard Simulated Benchmark Summary")
    print(format_summary_table(results))
    print("\nSimulation Assumptions:")
    print(f"- {SIMULATION_ASSUMPTIONS['matching_model']}")
    print(f"- {SIMULATION_ASSUMPTIONS['disclaimer']}")
    print(f"\nArtifacts written to: {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
