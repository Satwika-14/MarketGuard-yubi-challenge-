"""Unit, scenario, and edge-case tests for rolling volatility and toxicity detection."""

from __future__ import annotations

import math
import random

import pytest

from marketguard.config import ToxicityConfig
from marketguard.models import Fill, Side, ToxicityRegime, TradeEvent
from marketguard.toxicity import RollingVolatilityEstimator, ToxicityDetector


def test_rolling_volatility_handles_insufficient_and_zero_variance_data() -> None:
    est = RollingVolatilityEstimator(window=5)
    assert est.update(None) == 0.0
    assert est.update(100.0) == 0.0
    assert est.update(100.0) == 0.0  # Only 1 return observation so far.
    assert est.update(100.0) == 0.0  # Flat series -> zero volatility, finite.
    assert math.isfinite(est.current_volatility)

    # Bounded window drops older shocks once window fills.
    est.update(102.0)
    assert est.current_volatility > 0.0
    for _ in range(10):
        est.update(102.0)
    assert est.current_volatility == pytest.approx(0.0)
    assert est.observation_count == 5


def test_balanced_flow_produces_low_toxicity_and_normal_quoting() -> None:
    det = ToxicityDetector(ToxicityConfig())
    mid = 100.0
    for i in range(15):
        mid += 0.01 if i % 2 == 0 else -0.01
        trades = (
            TradeEvent(mid + 0.01, 5.0, Side.BUY, float(i)),
            TradeEvent(mid - 0.01, 5.0, Side.SELL, float(i)),
        )
        sig, resp = det.assess(float(i), mid, volatility=0.0005, trades=trades)

    assert 0.0 <= sig.score <= 1.0
    assert sig.regime is ToxicityRegime.NORMAL
    assert resp.spread_multiplier == pytest.approx(1.0)
    assert resp.size_multiplier == pytest.approx(1.0)
    assert resp.allow_bid and resp.allow_ask


def test_aggressive_buying_triggers_high_toxicity_and_pauses_ask_side() -> None:
    det = ToxicityDetector(ToxicityConfig())
    mid = 100.0
    for i in range(12):
        mid += 0.20
        trades = (
            TradeEvent(mid, 12.0, Side.BUY, float(i)),
            TradeEvent(mid, 8.0, Side.BUY, float(i)),
        )
        sig, resp = det.assess(float(i), mid, volatility=0.0004, trades=trades)

    assert sig.score >= 0.65
    assert sig.regime is ToxicityRegime.TOXIC
    assert sig.directional_bias > 0.8
    assert resp.allow_bid is True
    assert resp.allow_ask is False
    assert resp.spread_multiplier > 1.0
    assert resp.size_multiplier < 0.5


def test_aggressive_selling_triggers_high_toxicity_and_pauses_bid_side() -> None:
    det = ToxicityDetector(ToxicityConfig())
    mid = 100.0
    for i in range(12):
        mid -= 0.20
        trades = (
            TradeEvent(mid, 12.0, Side.SELL, float(i)),
            TradeEvent(mid, 8.0, Side.SELL, float(i)),
        )
        sig, resp = det.assess(float(i), mid, volatility=0.0004, trades=trades)

    assert sig.score >= 0.65
    assert sig.regime is ToxicityRegime.TOXIC
    assert sig.directional_bias < -0.8
    assert resp.allow_bid is False
    assert resp.allow_ask is True


def test_sudden_price_change_with_zero_volatility_and_missing_trades() -> None:
    det = ToxicityDetector(ToxicityConfig(min_vol_floor=0.0005))
    # Establish completely flat market with zero volatility and no trades.
    for i in range(5):
        sig, _ = det.assess(float(i), 100.0, volatility=0.0, trades=())
        assert sig.score == 0.0

    # Sudden 1% price jump with missing trades and zero prior volatility must not divide by zero.
    jump_sig, jump_resp = det.assess(5.0, 101.0, volatility=0.0, trades=())
    assert math.isfinite(jump_sig.score)
    assert 0.0 < jump_sig.score <= 1.0
    assert jump_sig.jump_shock == pytest.approx(1.0)
    assert jump_sig.directional_bias == pytest.approx(1.0)
    assert jump_resp.short_term_move > 0.0


def test_noisy_two_sided_order_flow_stays_below_toxic_threshold() -> None:
    rng = random.Random(99)
    det = ToxicityDetector(ToxicityConfig(trade_window=20))
    mid = 100.0
    scores: list[float] = []

    for i in range(40):
        # Random alternating noise in buys/sells and small jitter around 100.0.
        mid = 100.0 + rng.choice((-0.01, 0.0, 0.01))
        side_a = Side.BUY if i % 2 == 0 else Side.SELL
        side_b = Side.SELL if i % 2 == 0 else Side.BUY
        trades = (
            TradeEvent(mid, float(rng.randint(3, 6)), side_a, float(i)),
            TradeEvent(mid, float(rng.randint(3, 6)), side_b, float(i)),
        )
        sig = det.update(float(i), mid, volatility=0.0005, trades=trades)
        scores.append(sig.score)
        assert 0.0 <= sig.score <= 1.0

    assert max(scores[5:]) < 0.65


def test_moderate_toxicity_widens_spread_and_reduces_size() -> None:
    cfg = ToxicityConfig(
        elevated_threshold=0.35,
        toxic_threshold=0.75,
        moderate_spread_multiplier=1.8,
        moderate_size_multiplier=0.5,
    )
    det = ToxicityDetector(cfg)
    # One-sided buys without huge price jump -> moderate toxicity (score ~ 0.50).
    for i in range(8):
        sig, resp = det.assess(
            float(i),
            100.0,
            volatility=0.001,
            trades=(TradeEvent(100.0, 5.0, Side.BUY, float(i)),),
        )
    assert sig.regime is ToxicityRegime.ELEVATED
    assert resp.spread_multiplier == pytest.approx(1.8)
    assert resp.size_multiplier == pytest.approx(0.5)
    assert resp.allow_bid and resp.allow_ask


def test_bounded_memory_causal_and_deterministic() -> None:
    cfg = ToxicityConfig(trade_window=5, price_window=4, volatility_window=6, markout_window=5)
    det_a = ToxicityDetector(cfg)
    det_b = ToxicityDetector(cfg)

    for i in range(50):
        trades = (TradeEvent(100.0 + i * 0.01, 2.0, Side.BUY if i % 3 else Side.SELL, float(i)),)
        det_a.record_fills([Fill(f"f{i}", f"o{i}", "TEST", Side.BUY, 100.0, 1.0, float(i))])
        det_b.record_fills([Fill(f"f{i}", f"o{i}", "TEST", Side.BUY, 100.0, 1.0, float(i))])
        sig_a = det_a.update(float(i), 100.0 + i * 0.01, 0.0005, trades)
        sig_b = det_b.update(float(i), 100.0 + i * 0.01, 0.0005, trades)
        assert sig_a == sig_b

    assert len(det_a._trade_buckets) == 5
    assert len(det_a._recent_mids) == 4
    assert det_a._volatility_estimator.observation_count == 6
    assert len(det_a._markout_adverse_flags) <= 5
