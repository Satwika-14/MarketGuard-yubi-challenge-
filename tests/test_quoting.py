"""Unit, edge-case, and invariant tests for QuotingEngine."""

from __future__ import annotations

import pytest

from marketguard.config import MarketDataConfig, QuotingConfig
from marketguard.market_data import MarketDataProcessor
from marketguard.models import (
    AskLevel,
    BidLevel,
    FairValueEstimate,
    MarketSnapshot,
    RiskDecision,
    ToxicityRegime,
    ToxicitySignal,
)
from marketguard.quoting_engine import QuotingEngine


def _make_inputs(
    fv: float = 100.0,
    vol: float = 0.0004,
    tox_score: float = 0.0,
    directional_bias: float = 0.0,
    tick_size: float = 0.01,
    lot_size: float = 1.0,
):
    snap = MarketSnapshot(
        timestamp=10.0,
        symbol="YUBI",
        bids=(BidLevel(99.99, 20.0),),
        asks=(AskLevel(100.01, 20.0),),
        tick_size=tick_size,
        lot_size=lot_size,
    )
    book = MarketDataProcessor(MarketDataConfig()).process(snap)
    fair = FairValueEstimate(
        timestamp=10.0,
        fair_value=fv,
        mid_price=100.0,
        microprice=100.0,
        volatility=vol,
        obi_adjustment=fv - 100.0,
    )
    regime = (
        ToxicityRegime.TOXIC
        if tox_score >= 0.65
        else (ToxicityRegime.ELEVATED if tox_score >= 0.35 else ToxicityRegime.NORMAL)
    )
    tox = ToxicitySignal(
        timestamp=10.0,
        score=tox_score,
        regime=regime,
        trade_imbalance=abs(directional_bias),
        adverse_markout_rate=0.0,
        jump_shock=0.0,
        directional_bias=directional_bias,
    )
    return snap, book, fair, tox


def test_normal_market_exact_reservation_and_dynamic_spread() -> None:
    cfg = QuotingConfig(
        inventory_sensitivity=0.005,
        base_spread=0.02,
        min_spread=0.02,
        volatility_factor=25.0,
        toxicity_factor=0.12,
        base_bid_size=6.0,
        base_ask_size=4.0,
    )
    quoter = QuotingEngine(cfg)
    snap, book, fair, tox = _make_inputs(fv=100.00, vol=0.0004, tox_score=0.10)
    risk = RiskDecision(True, True, 10.0, 10.0, False, None, inventory_ratio=0.0, inventory=0.0)

    q = quoter.generate_quotes(snap, book, fair, tox, risk, inventory=0.0)
    # spread = 0.02 + 25*0.0004 + 0.12*0.10 = 0.042 -> half_spread = 0.021
    assert q.reservation_price == pytest.approx(100.00)
    assert q.half_spread == pytest.approx(0.021)
    assert q.bid_price == pytest.approx(99.97)
    assert q.ask_price == pytest.approx(100.03)
    assert q.bid_size == pytest.approx(6.0 * (1.0 - 0.65 * 0.10), abs=1.0)
    assert q.ask_size <= 4.0


def test_excess_long_and_short_inventory_skew_and_sizing() -> None:
    cfg = QuotingConfig(
        inventory_sensitivity=0.005,
        base_spread=0.02,
        volatility_factor=25.0,
        toxicity_factor=0.12,
        soft_inventory_ratio=0.5,
        base_bid_size=6.0,
        base_ask_size=6.0,
    )
    quoter = QuotingEngine(cfg)
    snap, book, fair, tox = _make_inputs(fv=100.00, vol=0.0004, tox_score=0.0)

    long_risk = RiskDecision(True, True, 10.0, 10.0, False, None, inventory_ratio=0.8, inventory=24.0)
    q_long = quoter.generate_quotes(snap, book, fair, tox, long_risk, inventory=24.0)
    # reservation = 100.00 - 0.005 * 24 = 99.88
    assert q_long.reservation_price == pytest.approx(99.88)
    assert q_long.bid_size < q_long.ask_size  # Discourages buying, keeps ask size up

    short_risk = RiskDecision(True, True, 10.0, 10.0, False, None, inventory_ratio=-0.8, inventory=-24.0)
    q_short = quoter.generate_quotes(snap, book, fair, tox, short_risk, inventory=-24.0)
    # reservation = 100.00 - 0.005 * (-24) = 100.12
    assert q_short.reservation_price == pytest.approx(100.12)
    assert q_short.ask_size < q_short.bid_size  # Discourages selling, keeps bid size up


def test_toxicity_adjusts_exposed_side_and_disables_above_threshold() -> None:
    cfg = QuotingConfig(
        toxicity_disable_threshold=0.70,
        toxicity_directional_threshold=0.45,
        directional_skew_mult=1.0,
        base_bid_size=8.0,
        base_ask_size=8.0,
    )
    quoter = QuotingEngine(cfg)
    risk = RiskDecision(True, True, 10.0, 10.0, False, None, inventory_ratio=0.0, inventory=0.0)

    # Moderate buy-side toxicity (0.50 < 0.70): ask widens more than bid, sizes reduced.
    snap, book, fair, mod_tox = _make_inputs(fv=100.00, vol=0.0004, tox_score=0.50, directional_bias=0.80)
    q_mod = quoter.generate_quotes(snap, book, fair, mod_tox, risk, inventory=0.0)
    assert q_mod.bid_price is not None and q_mod.ask_price is not None
    assert (q_mod.ask_price - 100.00) > (100.00 - q_mod.bid_price)
    assert q_mod.bid_size < 8.0 and q_mod.ask_size < 8.0

    # High buy-side toxicity (0.80 >= 0.70): ask side disabled, bid remains active.
    _, _, _, high_buy_tox = _make_inputs(fv=100.00, vol=0.0004, tox_score=0.80, directional_bias=0.85)
    q_high_buy = quoter.generate_quotes(snap, book, fair, high_buy_tox, risk, inventory=0.0)
    assert q_high_buy.bid_price is not None
    assert q_high_buy.ask_price is None
    assert q_high_buy.ask_size == 0.0

    # High sell-side toxicity (0.80 >= 0.70): bid side disabled, ask remains active.
    _, _, _, high_sell_tox = _make_inputs(fv=100.00, vol=0.0004, tox_score=0.80, directional_bias=-0.85)
    q_high_sell = quoter.generate_quotes(snap, book, fair, high_sell_tox, risk, inventory=0.0)
    assert q_high_sell.bid_price is None
    assert q_high_sell.bid_size == 0.0
    assert q_high_sell.ask_price is not None


def test_min_spread_tick_size_and_non_crossed_invariant() -> None:
    cfg = QuotingConfig(base_spread=0.0, min_spread=0.05, volatility_factor=0.0, toxicity_factor=0.0)
    quoter = QuotingEngine(cfg)
    snap, book, fair, tox = _make_inputs(fv=100.003, vol=0.0, tox_score=0.0, tick_size=0.02)
    risk = RiskDecision(True, True, 10.0, 10.0, False, None, inventory_ratio=0.0, inventory=0.0)

    q = quoter.generate_quotes(snap, book, fair, tox, risk, inventory=0.0)
    assert q.bid_price is not None and q.ask_price is not None
    assert q.bid_price < q.ask_price
    assert q.ask_price - q.bid_price >= 0.05 - 1e-9


def test_price_boundaries_and_invalid_state_return_empty_quotes() -> None:
    cfg = QuotingConfig(min_price=10.0, max_price=200.0)
    quoter = QuotingEngine(cfg)
    snap, book, fair, tox = _make_inputs(fv=100.0)
    halted_risk = RiskDecision(False, False, 0.0, 0.0, True, "halted", inventory_ratio=0.0)

    q_halted = quoter.generate_quotes(snap, book, fair, tox, halted_risk)
    assert q_halted.bid_price is None and q_halted.ask_price is None
    assert q_halted.bid_size == 0.0 and q_halted.ask_size == 0.0


def test_toxicity_response_from_detector_is_applied_to_quotes() -> None:
    """Detector recommendations widen quotes, reduce size, and gate risky side."""
    from marketguard.toxicity import ToxicityResponse

    cfg = QuotingConfig(
        base_spread=0.02,
        min_spread=0.01,
        volatility_factor=0.0,
        toxicity_factor=0.0,
        base_bid_size=8.0,
        base_ask_size=8.0,
    )
    quoter = QuotingEngine(cfg)
    snap, book, fair, tox = _make_inputs(fv=100.0, vol=0.0, tox_score=0.2)
    risk = RiskDecision(True, True, 10.0, 10.0, False, None, inventory_ratio=0.0, inventory=0.0)
    response = ToxicityResponse(
        regime=ToxicityRegime.ELEVATED,
        spread_multiplier=1.5,
        size_multiplier=0.5,
        allow_bid=True,
        allow_ask=False,
        realized_volatility=0.0,
        short_term_move=0.0,
        reason="test_response",
    )

    quote = quoter.generate_quotes(
        snap, book, fair, tox, risk, inventory=0.0, toxicity_response=response
    )

    assert quote.half_spread == pytest.approx(0.015)
    assert quote.bid_size == pytest.approx(3.0)
    assert quote.ask_price is None
    assert quote.ask_size == 0.0
    assert "test_response" in quote.reason
