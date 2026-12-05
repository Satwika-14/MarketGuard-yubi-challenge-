"""End-to-end invariant, reproducibility, and adversarial scenario tests."""

from __future__ import annotations

import math
from pathlib import Path

import pytest

from marketguard.config import MarketGuardConfig
from marketguard.market_data import load_market_snapshots
from marketguard.simulator import (
    SCENARIO_NAMES,
    MarketSimulator,
    generate_synthetic_scenario,
)


def _assert_trace_invariants(result, config: MarketGuardConfig) -> None:
    tick = config.simulation.tick_size
    assert len(result.traces) > 0
    for trace in result.traces:
        assert math.isfinite(trace.mid_price) and trace.mid_price > 0.0
        assert math.isfinite(trace.fair_value) and trace.fair_value > 0.0
        assert 0.0 <= trace.toxicity_score <= 1.0
        assert -1.0 <= trace.obi <= 1.0
        assert trace.drawdown >= 0.0
        assert abs(trace.inventory) <= config.risk.max_inventory + 1e-6

        if trace.bid_price is not None and trace.ask_price is not None:
            assert trace.bid_price < trace.ask_price
        if trace.bid_price is not None:
            ticks = trace.bid_price / tick
            assert abs(ticks - round(ticks)) < 1e-5
        if trace.ask_price is not None:
            ticks = trace.ask_price / tick
            assert abs(ticks - round(ticks)) < 1e-5


@pytest.mark.parametrize("scenario_name", SCENARIO_NAMES)
def test_adversarial_scenarios_satisfy_all_invariants(scenario_name: str) -> None:
    cfg = MarketGuardConfig()
    snapshots = generate_synthetic_scenario(scenario_name, cfg, num_ticks=120, seed=77)
    result = MarketSimulator(cfg).run(scenario_name, snapshots)
    _assert_trace_invariants(result, cfg)
    assert result.metrics.runtime_seconds < 10.0


def test_sample_market_replay_invariants() -> None:
    cfg = MarketGuardConfig()
    data_path = Path(__file__).resolve().parents[1] / "data" / "sample_market.json"
    snapshots = load_market_snapshots(data_path)
    result = MarketSimulator(cfg).run("sample_replay", snapshots)
    _assert_trace_invariants(result, cfg)
    assert result.metrics.ticks_processed == len(snapshots)


def test_simulation_is_deterministic_for_fixed_seed() -> None:
    cfg = MarketGuardConfig()
    snaps_a = generate_synthetic_scenario("toxic_informed_sweep", cfg, num_ticks=80, seed=123)
    snaps_b = generate_synthetic_scenario("toxic_informed_sweep", cfg, num_ticks=80, seed=123)
    res_a = MarketSimulator(cfg).run("toxic_informed_sweep", snaps_a)
    res_b = MarketSimulator(cfg).run("toxic_informed_sweep", snaps_b)
    assert res_a.metrics.total_pnl == pytest.approx(res_b.metrics.total_pnl)
    assert res_a.metrics.fill_count == res_b.metrics.fill_count
    assert res_a.metrics.max_drawdown == pytest.approx(res_b.metrics.max_drawdown)
