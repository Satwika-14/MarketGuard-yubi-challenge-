"""Unit and boundary tests for RiskManager enforcement."""

from __future__ import annotations

import math

import pytest

from marketguard.config import RiskConfig
from marketguard.models import PortfolioState, QuoteDecision
from marketguard.risk_manager import RiskManager


def test_risk_manager_enforces_max_inventory_and_max_order_size() -> None:
    rm = RiskManager(RiskConfig(max_inventory=25.0, max_order_size=5.0, soft_inventory_ratio=0.6))

    balanced = PortfolioState(cash=10000.0, inventory=0.0, peak_equity=10000.0)
    dec_bal = rm.evaluate(balanced, mid_price=100.0, lot_size=1.0)
    assert dec_bal.allow_bid and dec_bal.allow_ask
    assert dec_bal.max_bid_size == 5.0 and dec_bal.max_ask_size == 5.0

    # At max long inventory: no more buying allowed, selling still permitted.
    max_long = PortfolioState(cash=7500.0, inventory=25.0, peak_equity=10000.0)
    dec_long = rm.evaluate(max_long, mid_price=100.0, lot_size=1.0)
    assert not dec_long.allow_bid
    assert dec_long.max_bid_size == 0.0
    assert dec_long.allow_ask
    assert dec_long.max_ask_size == 5.0


def test_risk_manager_blocks_mid_price_outside_boundaries() -> None:
    rm = RiskManager(RiskConfig(min_price=1.0, max_price=500.0))
    portfolio = PortfolioState(cash=10000.0, inventory=0.0, peak_equity=10000.0)

    low_dec = rm.evaluate(portfolio, mid_price=0.5, lot_size=1.0)
    assert not low_dec.allow_bid and not low_dec.allow_ask

    high_dec = rm.evaluate(portfolio, mid_price=600.0, lot_size=1.0)
    assert not high_dec.allow_bid and not high_dec.allow_ask

    nan_dec = rm.evaluate(portfolio, mid_price=math.nan, lot_size=1.0)
    assert not nan_dec.allow_bid and not nan_dec.allow_ask


def test_validate_quote_enforces_spread_size_and_price_boundaries() -> None:
    rm = RiskManager(RiskConfig(max_order_size=10.0, min_price=50.0, max_price=150.0, max_quote_deviation_pct=0.10))

    valid_q = QuoteDecision(1.0, "YUBI", 99.98, 5.0, 100.02, 5.0, 100.0, 0.02)
    assert rm.validate_quote(valid_q, mid_price=100.0, min_spread=0.02, tick_size=0.01)

    # Spread narrower than min_spread must be rejected.
    tight_q = QuoteDecision(1.0, "YUBI", 99.99, 5.0, 100.00, 5.0, 99.995, 0.005)
    assert not rm.validate_quote(tight_q, mid_price=100.0, min_spread=0.02, tick_size=0.01)

    # Order size above max_order_size must be rejected.
    oversized_q = QuoteDecision(1.0, "YUBI", 99.95, 12.0, 100.05, 5.0, 100.0, 0.05)
    assert not rm.validate_quote(oversized_q, mid_price=100.0, min_spread=0.02, tick_size=0.01)

    # Quote outside [min_price, max_price] must be rejected.
    out_of_bounds_q = QuoteDecision(1.0, "YUBI", 45.0, 5.0, 100.05, 5.0, 72.5, 27.5)
    assert not rm.validate_quote(out_of_bounds_q, mid_price=100.0, min_spread=0.02, tick_size=0.01)
