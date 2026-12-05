"""Tests for simulated execution, duplicate/double-fill guards, accounting, and 6 scenarios."""

from __future__ import annotations

import pytest

from marketguard.config import MarketGuardConfig, QuotingConfig, RiskConfig
from marketguard.models import OrderStatus, Side
from marketguard.order_manager import OrderExecutionError, SimulatedOrderManager
from marketguard.simulator import (
    SCENARIO_NAMES,
    MarketSimulator,
    ScenarioParameters,
    generate_synthetic_scenario,
)


def test_partial_and_complete_fills_and_double_fill_prevention() -> None:
    om = SimulatedOrderManager(QuotingConfig(), RiskConfig(initial_cash=10000.0))
    order = om.place_order("YUBI", Side.BUY, price=100.0, size=10.0, timestamp=1.0)
    assert order.status is OrderStatus.OPEN

    # Partial fill of 4 units.
    om.apply_fill(order.order_id, fill_price=100.0, fill_size=4.0, timestamp=2.0, mid_at_fill=100.02, fee_bps=0.0)
    assert order.status is OrderStatus.PARTIALLY_FILLED
    assert order.remaining_size == pytest.approx(6.0)
    assert len(om.get_active_orders()) == 1

    # Complete remaining 6 units.
    om.apply_fill(order.order_id, fill_price=100.0, fill_size=6.0, timestamp=3.0, mid_at_fill=100.02, fee_bps=0.0)
    assert order.status is OrderStatus.FILLED
    assert order.remaining_size == pytest.approx(0.0)
    assert len(om.get_active_orders()) == 0

    # Attempting to fill an already-filled order must raise OrderExecutionError.
    with pytest.raises(OrderExecutionError, match="already-filled"):
        om.apply_fill(order.order_id, fill_price=100.0, fill_size=1.0, timestamp=4.0, mid_at_fill=100.0, fee_bps=0.0)


def test_modify_cancel_and_duplicate_quote_key_prevention() -> None:
    om = SimulatedOrderManager(QuotingConfig(), RiskConfig(initial_cash=10000.0))
    order = om.place_order("YUBI", Side.BUY, price=99.95, size=5.0, timestamp=1.0)

    # Placing second active order with same default quote key must fail.
    with pytest.raises(OrderExecutionError, match="Duplicate active order"):
        om.place_order("YUBI", Side.BUY, price=99.96, size=5.0, timestamp=1.5)

    # Modify price & size safely.
    mod = om.modify_order(order.order_id, new_price=99.97, new_size=8.0, timestamp=2.0)
    assert mod.price == pytest.approx(99.97)
    assert mod.size == pytest.approx(8.0)
    assert om.orders_modified == 1

    # Partial fill 3, then verify cannot shrink below filled_size=3.
    om.apply_fill(order.order_id, fill_price=99.97, fill_size=3.0, timestamp=2.5, mid_at_fill=100.0, fee_bps=0.0)
    with pytest.raises(OrderExecutionError, match="below filled_size"):
        om.modify_order(order.order_id, new_price=99.97, new_size=2.0, timestamp=3.0)

    # Cancel remaining open order and verify cancelled order cannot be filled.
    cancelled = om.cancel_order(order.order_id, timestamp=3.5)
    assert cancelled is not None and cancelled.status is OrderStatus.CANCELLED
    assert om.orders_cancelled == 1
    assert len(om.get_active_orders()) == 0
    with pytest.raises(OrderExecutionError):
        om.apply_fill(order.order_id, fill_price=99.97, fill_size=1.0, timestamp=4.0, mid_at_fill=100.0, fee_bps=0.0)


def test_buy_sell_accounting_and_positive_transaction_costs() -> None:
    om = SimulatedOrderManager(QuotingConfig(), RiskConfig(initial_cash=10000.0))

    # Buy 5 @ 100.00 with 10 bps transaction cost (fee = 500 * 0.001 = 0.50).
    b = om.place_order("YUBI", Side.BUY, price=100.00, size=5.0, timestamp=1.0)
    om.apply_fill(b.order_id, fill_price=100.00, fill_size=5.0, timestamp=1.0, mid_at_fill=100.02, fee_bps=10.0)
    assert om.portfolio.inventory == pytest.approx(5.0)
    assert om.portfolio.cash == pytest.approx(10000.0 - 500.0 - 0.50)

    # Sell 5 @ 100.20 with 10 bps transaction cost (fee = 501 * 0.001 = 0.501).
    s = om.place_order("YUBI", Side.SELL, price=100.20, size=5.0, timestamp=2.0)
    om.apply_fill(s.order_id, fill_price=100.20, fill_size=5.0, timestamp=2.0, mid_at_fill=100.18, fee_bps=10.0)
    assert om.portfolio.inventory == pytest.approx(0.0)
    expected_cash = 10000.0 - 500.0 - 0.50 + 501.0 - 0.501
    assert om.portfolio.cash == pytest.approx(expected_cash)
    assert om.portfolio.fees_paid == pytest.approx(1.001)
    assert om.portfolio.realized_pnl == pytest.approx(1.0 - 1.001)


@pytest.mark.parametrize("scenario_name", SCENARIO_NAMES)
def test_all_six_scenarios_and_metrics_invariants(scenario_name: str) -> None:
    cfg = MarketGuardConfig()
    snaps = generate_synthetic_scenario(scenario_name, cfg, num_ticks=100, seed=55)
    result = MarketSimulator(cfg).run(scenario_name, snaps, split="in_sample")
    m = result.metrics

    assert m.ticks_processed == 100
    assert m.gross_pnl == pytest.approx(m.total_pnl + m.fees_paid, abs=1e-9)
    assert 0.0 <= m.fill_rate <= 1.0
    assert m.orders_placed >= m.orders_cancelled
    assert m.inventory_exposure_notional >= 0.0
    assert m.max_abs_inventory <= cfg.risk.max_inventory + 1e-6


def test_out_of_sample_differs_from_in_sample_and_stays_valid() -> None:
    cfg = MarketGuardConfig()
    in_snaps = generate_synthetic_scenario("normal_balanced_market", cfg, num_ticks=100, seed=42)
    oos_snaps = generate_synthetic_scenario(
        "normal_balanced_market",
        cfg,
        num_ticks=100,
        seed=5042,
        params=ScenarioParameters(initial_mid=120.0, volatility_scale=1.2, depth_scale=0.8),
    )
    res_in = MarketSimulator(cfg).run("normal_balanced_market", in_snaps, split="in_sample")
    res_oos = MarketSimulator(cfg).run("normal_balanced_market", oos_snaps, split="out_sample")

    assert res_in.traces[0].mid_price != res_oos.traces[0].mid_price
    assert res_oos.metrics.split == "out_sample"
    assert res_oos.metrics.gross_pnl == pytest.approx(res_oos.metrics.total_pnl + res_oos.metrics.fees_paid, abs=1e-9)
