"""Unit and accounting-invariant tests for risk management and order execution."""

from __future__ import annotations

import pytest

from marketguard.config import QuotingConfig, RiskConfig
from marketguard.models import PortfolioState, QuoteDecision, Side
from marketguard.order_manager import SimulatedOrderManager
from marketguard.risk_manager import RiskManager


def test_risk_manager_enforces_hard_inventory_bounds() -> None:
    rm = RiskManager(RiskConfig(max_inventory=20.0, max_order_size=5.0))
    long_cap = PortfolioState(cash=10000.0, inventory=20.0, peak_equity=10000.0)
    dec_long = rm.evaluate(long_cap, mid_price=100.0, lot_size=1.0)
    assert not dec_long.allow_bid
    assert dec_long.allow_ask
    assert dec_long.max_bid_size == 0.0
    assert dec_long.max_ask_size == 5.0

    short_cap = PortfolioState(cash=12000.0, inventory=-20.0, peak_equity=10000.0)
    dec_short = rm.evaluate(short_cap, mid_price=100.0, lot_size=1.0)
    assert dec_short.allow_bid
    assert not dec_short.allow_ask
    assert dec_short.max_ask_size == 0.0


def test_risk_manager_drawdown_circuit_breaker_halts_trading() -> None:
    rm = RiskManager(RiskConfig(max_drawdown=100.0, initial_cash=10000.0))
    portfolio = PortfolioState(cash=9850.0, inventory=0.0, peak_equity=10000.0)
    dec = rm.evaluate(portfolio, mid_price=100.0, lot_size=1.0)
    assert dec.halt_trading
    assert portfolio.halted
    assert not dec.allow_bid
    assert not dec.allow_ask


def test_risk_manager_rejects_excessive_quote_deviation() -> None:
    rm = RiskManager(RiskConfig(max_quote_deviation_pct=0.05))
    bad_quote = QuoteDecision(
        timestamp=1.0,
        symbol="TEST",
        bid_price=90.0,
        bid_size=1.0,
        ask_price=101.0,
        ask_size=1.0,
        reservation_price=95.5,
        half_spread=5.5,
    )
    assert not rm.validate_quote(bad_quote, mid_price=100.0)


def test_order_manager_cash_inventory_and_pnl_conservation() -> None:
    om = SimulatedOrderManager(
        QuotingConfig(quote_replace_tolerance_ticks=0.5),
        RiskConfig(initial_cash=10000.0),
    )

    # Buy 4 @ 100, then sell 6 @ 102 (flips +4 -> -2) with maker rebate -1 bps.
    b = om.place_order("TEST", Side.BUY, price=100.0, size=4.0, timestamp=1.0)
    om.apply_fill(b.order_id, fill_price=100.0, fill_size=4.0, timestamp=1.0, mid_at_fill=100.0, fee_bps=-1.0)

    s = om.place_order("TEST", Side.SELL, price=102.0, size=6.0, timestamp=2.0)
    om.apply_fill(s.order_id, fill_price=102.0, fill_size=2.0, timestamp=2.0, mid_at_fill=102.0, fee_bps=-1.0)
    om.apply_fill(s.order_id, fill_price=102.0, fill_size=4.0, timestamp=3.0, mid_at_fill=102.0, fee_bps=-1.0)

    assert om.portfolio.inventory == pytest.approx(-2.0)
    mark_mid = 101.0
    equity = om.portfolio.mark_to_market_equity(mark_mid)
    total_pnl = equity - 10000.0
    decomposed_pnl = om.portfolio.realized_pnl + om.portfolio.unrealized_pnl(mark_mid)
    assert total_pnl == pytest.approx(decomposed_pnl, abs=1e-9)


def test_order_manager_quote_sync_avoids_churn_within_tolerance() -> None:
    om = SimulatedOrderManager(QuotingConfig(quote_replace_tolerance_ticks=1.0), RiskConfig())
    q1 = QuoteDecision(1.0, "TEST", 99.98, 5.0, 100.02, 5.0, 100.0, 0.02)
    om.sync_quotes(q1, tick_size=0.01)
    bid_id = om.active_bid.order_id
    ask_id = om.active_ask.order_id

    # Within 1 tick tolerance: should keep same orders open.
    q2 = QuoteDecision(2.0, "TEST", 99.99, 5.0, 100.01, 5.0, 100.0, 0.01)
    om.sync_quotes(q2, tick_size=0.01)
    assert om.active_bid.order_id == bid_id
    assert om.active_ask.order_id == ask_id
