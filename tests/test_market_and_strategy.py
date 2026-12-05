"""Unit and edge-case tests for market data, fair value, toxicity, and quoting."""

from __future__ import annotations

import pytest

from marketguard.config import (
    FairValueConfig,
    MarketDataConfig,
    QuotingConfig,
    ToxicityConfig,
)
from marketguard.fair_value import FairValueEstimator
from marketguard.market_data import MarketDataError, MarketDataProcessor, parse_snapshot
from marketguard.models import (
    Fill,
    MarketSnapshot,
    OrderBookLevel,
    RiskDecision,
    Side,
    ToxicityRegime,
    TradePrint,
)
from marketguard.quoting_engine import QuotingEngine
from marketguard.toxicity import ToxicityDetector


def _make_snapshot(
    ts: float = 1000.0,
    bids: tuple[tuple[float, float], ...] = ((99.99, 20.0), (99.98, 20.0)),
    asks: tuple[tuple[float, float], ...] = ((100.01, 20.0), (100.02, 20.0)),
    trades: tuple[TradePrint, ...] = (),
) -> MarketSnapshot:
    return MarketSnapshot(
        timestamp=ts,
        symbol="TEST",
        bids=tuple(OrderBookLevel(p, s) for p, s in bids),
        asks=tuple(OrderBookLevel(p, s) for p, s in asks),
        trades=trades,
        tick_size=0.01,
        lot_size=1.0,
    )


def test_microprice_and_obi_skew_toward_thinner_side() -> None:
    proc = MarketDataProcessor(MarketDataConfig(obi_levels=2, obi_decay=0.5))
    snap = _make_snapshot(
        bids=((100.00, 50.0), (99.99, 40.0)),
        asks=((100.10, 10.0), (100.11, 10.0)),
    )
    book = proc.process(snap)
    assert book.mid_price == pytest.approx(100.05)
    assert book.microprice is not None and book.microprice > book.mid_price
    assert 0.0 < book.obi <= 1.0
    assert not book.is_crossed
    assert not book.is_one_sided


def test_one_sided_and_crossed_book_edge_cases() -> None:
    proc = MarketDataProcessor(MarketDataConfig())
    fv = FairValueEstimator(FairValueConfig())

    one_sided = _make_snapshot(bids=(), asks=((100.01, 10.0),))
    book_one = proc.process(one_sided)
    assert book_one.is_one_sided
    assert book_one.mid_price is None
    assert fv.update(book_one) is None

    crossed = _make_snapshot(bids=((100.05, 10.0),), asks=((100.00, 10.0),))
    book_cross = proc.process(crossed)
    assert book_cross.is_crossed
    assert fv.update(book_cross) is None


def test_malformed_snapshot_raises_clear_error() -> None:
    with pytest.raises(MarketDataError, match="Missing required field"):
        parse_snapshot({"timestamp": 1.0, "symbol": "X"})


def test_ewma_volatility_bounds_on_flat_and_gapping_markets() -> None:
    proc = MarketDataProcessor(MarketDataConfig())
    cfg = FairValueConfig(min_vol=0.0005, initial_vol=0.002, max_vol=0.02, ewma_alpha=0.5)
    est = FairValueEstimator(cfg)

    for i in range(30):
        book = proc.process(_make_snapshot(ts=float(i)))
        res = est.update(book)
        assert res is not None
    assert est.current_volatility >= cfg.min_vol

    # Sudden 10% jump should clamp at max_vol.
    gap_book = proc.process(
        _make_snapshot(ts=31.0, bids=((110.00, 10.0),), asks=((110.02, 10.0),))
    )
    gap_fv = est.update(gap_book)
    assert gap_fv is not None
    assert gap_fv.volatility <= cfg.max_vol


def test_toxicity_detector_rises_with_one_sided_flow_and_adverse_markouts() -> None:
    det = ToxicityDetector(ToxicityConfig(trade_window=10, markout_horizon=1))
    calm_trades = (
        TradePrint(100.0, 5.0, Side.BUY, 1.0),
        TradePrint(100.0, 5.0, Side.SELL, 1.0),
    )
    calm_sig = det.update(1.0, 100.0, 0.001, calm_trades)
    assert calm_sig.regime is ToxicityRegime.NORMAL

    # Record a fill that immediately moves adversely, plus one-sided buy sweep.
    det.record_fills(
        [Fill("f1", "o1", "TEST", Side.SELL, price=100.0, size=5.0, timestamp=1.0, mid_at_fill=100.0)]
    )
    sweep_trades = tuple(TradePrint(100.5, 10.0, Side.BUY, 2.0) for _ in range(5))
    toxic_sig = det.update(2.0, 100.8, 0.001, sweep_trades)
    assert toxic_sig.score > calm_sig.score
    assert toxic_sig.directional_bias > 0.5
    assert toxic_sig.adverse_markout_rate == pytest.approx(1.0)


def test_quoting_engine_inventory_skew_and_toxicity_widening() -> None:
    proc = MarketDataProcessor(MarketDataConfig())
    fv_est = FairValueEstimator(FairValueConfig())
    snap = _make_snapshot()
    book = proc.process(snap)
    fv = fv_est.update(book)
    assert fv is not None

    quoter = QuotingEngine(QuotingConfig())
    det = ToxicityDetector(ToxicityConfig())
    low_tox = det.update(1.0, 100.0, 0.001, ())

    neutral_risk = RiskDecision(True, True, 10.0, 10.0, False, None, inventory_ratio=0.0)
    long_risk = RiskDecision(True, True, 10.0, 10.0, False, None, inventory_ratio=0.8)

    q_neutral = quoter.generate_quotes(snap, book, fv, low_tox, neutral_risk)
    q_long = quoter.generate_quotes(snap, book, fv, low_tox, long_risk)

    assert q_neutral.reservation_price is not None and q_long.reservation_price is not None
    assert q_long.reservation_price < q_neutral.reservation_price
    assert q_neutral.bid_price is not None and q_neutral.ask_price is not None
    assert q_neutral.bid_price < q_neutral.ask_price

    # Higher toxicity must widen half-spread.
    high_tox = det.update(
        2.0,
        100.5,
        0.001,
        tuple(TradePrint(100.5, 10.0, Side.BUY, 2.0) for _ in range(8)),
    )
    q_toxic = quoter.generate_quotes(snap, book, fv, high_tox, neutral_risk)
    assert q_toxic.half_spread > q_neutral.half_spread
