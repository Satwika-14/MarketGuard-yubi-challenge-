"""Focused unit and edge-case tests for models, market_data, and fair_value."""

from __future__ import annotations

import math

import pytest

from marketguard.config import FairValueConfig, MarketDataConfig
from marketguard.fair_value import FairValueEstimator
from marketguard.market_data import (
    MarketDataError,
    MarketDataProcessor,
    parse_snapshot,
)
from marketguard.models import (
    AskLevel,
    BidLevel,
    MarketSnapshot,
    OrderBook,
    OrderBookLevel,
    Side,
    TradeEvent,
)


def test_typed_models_construction_and_orderbook_properties() -> None:
    bids = (BidLevel(100.00, 60.0), BidLevel(99.98, 20.0))
    asks = (AskLevel(100.04, 15.0), AskLevel(100.06, 5.0))
    trades = (TradeEvent(price=100.04, size=2.0, side=Side.BUY, timestamp=1000.0),)

    snap = MarketSnapshot(timestamp=1000.0, symbol="YUBI", bids=bids, asks=asks, trades=trades)
    book = snap.order_book

    assert isinstance(book, OrderBook)
    assert book.best_bid == pytest.approx(100.00)
    assert book.best_ask == pytest.approx(100.04)
    assert not book.is_empty
    assert not book.is_one_sided
    assert not book.is_crossed


@pytest.mark.parametrize("bad_price", [0.0, -1.5, math.nan, math.inf, -math.inf])
def test_reject_invalid_or_negative_prices(bad_price: float) -> None:
    with pytest.raises(ValueError):
        OrderBookLevel(price=bad_price, size=10.0)
    with pytest.raises(ValueError):
        TradeEvent(price=bad_price, size=1.0, side=Side.BUY, timestamp=1.0)


@pytest.mark.parametrize("bad_size", [-0.1, -10.0, math.nan, math.inf])
def test_reject_negative_or_nonfinite_quantities(bad_size: float) -> None:
    with pytest.raises(ValueError):
        OrderBookLevel(price=100.0, size=bad_size)
    with pytest.raises(ValueError):
        TradeEvent(price=100.0, size=bad_size, side=Side.SELL, timestamp=1.0)


@pytest.mark.parametrize(
    "raw_payload",
    [
        {"timestamp": 1.0, "symbol": "YUBI", "bids": []},
        {"timestamp": None, "symbol": "YUBI", "bids": [], "asks": []},
        {"timestamp": 1.0, "symbol": "YUBI", "bids": [{"price": 100.0}], "asks": []},
        {"timestamp": 1.0, "symbol": "YUBI", "bids": [{"price": None, "size": 5.0}], "asks": []},
        {
            "timestamp": 1.0,
            "symbol": "YUBI",
            "bids": [{"price": 100.0, "size": 5.0}],
            "asks": [{"price": 100.1, "size": 5.0}],
            "trades": [{"price": 100.0, "size": 1.0}],
        },
    ],
)
def test_detect_missing_values_in_raw_snapshot(raw_payload: dict) -> None:
    with pytest.raises(MarketDataError, match="Missing required field"):
        parse_snapshot(raw_payload)


def test_empty_order_book_is_handled_and_blocked_from_strategy() -> None:
    proc = MarketDataProcessor(MarketDataConfig())
    fv = FairValueEstimator(FairValueConfig())

    empty_snap = MarketSnapshot(timestamp=10.0, symbol="YUBI", bids=(), asks=())
    state = proc.process(empty_snap)

    assert state.is_empty
    assert state.is_one_sided
    assert not state.is_valid
    assert state.invalid_reason == "empty_order_book"
    assert state.best_bid is None
    assert state.best_ask is None
    assert state.mid_price is None
    assert state.spread is None
    assert state.imbalance == 0.0

    assert fv.update(state) is None
    with pytest.raises(MarketDataError, match="Invalid MarketState"):
        proc.validate_for_strategy(state)


def test_stale_market_data_detection_by_age_and_timestamp_regression() -> None:
    proc = MarketDataProcessor(MarketDataConfig(max_staleness_seconds=2.0))
    fv = FairValueEstimator(FairValueConfig())

    fresh_snap = MarketSnapshot(
        timestamp=100.0,
        symbol="YUBI",
        bids=(BidLevel(100.0, 10.0),),
        asks=(AskLevel(100.1, 10.0),),
    )
    fresh_state = proc.process(fresh_snap, current_time=101.0)
    assert fresh_state.is_valid
    assert not fresh_state.is_stale
    assert fv.update(fresh_state) is not None

    # Age = 105.0 - 101.5 = 3.5s > 2.0s max_staleness_seconds
    aged_snap = MarketSnapshot(
        timestamp=101.5,
        symbol="YUBI",
        bids=(BidLevel(100.0, 10.0),),
        asks=(AskLevel(100.1, 10.0),),
    )
    aged_state = proc.process(aged_snap, current_time=105.0)
    assert aged_state.is_stale
    assert not aged_state.is_valid
    assert fv.update(aged_state) is None

    # Regressing / duplicate timestamp also flagged as stale and blocked.
    dup_state = proc.process(fresh_snap, current_time=101.5)
    assert dup_state.is_stale
    assert not dup_state.is_valid
    assert fv.update(dup_state) is None


def test_exact_calculations_and_fair_value_numerical_example() -> None:
    proc = MarketDataProcessor(MarketDataConfig(obi_levels=2, obi_decay=0.0))
    fv_est = FairValueEstimator(FairValueConfig(sensitivity=0.05))

    snap = MarketSnapshot(
        timestamp=1.0,
        symbol="YUBI",
        bids=(BidLevel(100.00, 60.0), BidLevel(99.98, 20.0)),
        asks=(AskLevel(100.04, 15.0), AskLevel(100.06, 5.0)),
    )
    state = proc.process(snap)

    assert state.is_valid
    assert state.best_bid == pytest.approx(100.00)
    assert state.best_ask == pytest.approx(100.04)
    assert state.mid_price == pytest.approx(100.02)
    assert state.spread == pytest.approx(0.04)
    assert state.bid_volume == pytest.approx(80.0)
    assert state.ask_volume == pytest.approx(20.0)
    assert state.imbalance == pytest.approx(0.60)

    fv = fv_est.update(state)
    assert fv is not None
    # fair_value = 100.02 + 0.05 * 0.60 = 100.05
    assert fv.obi_adjustment == pytest.approx(0.03)
    assert fv.fair_value == pytest.approx(100.05)


def test_zero_total_volume_handled_safely() -> None:
    proc = MarketDataProcessor(MarketDataConfig(obi_levels=2, obi_decay=0.0))
    fv_est = FairValueEstimator(FairValueConfig(sensitivity=0.05))

    snap = MarketSnapshot(
        timestamp=1.0,
        symbol="YUBI",
        bids=(BidLevel(100.00, 0.0),),
        asks=(AskLevel(100.04, 0.0),),
    )
    state = proc.process(snap)

    assert state.is_valid
    assert state.bid_volume == 0.0
    assert state.ask_volume == 0.0
    assert state.imbalance == 0.0

    fv = fv_est.update(state)
    assert fv is not None
    assert fv.fair_value == pytest.approx(100.02)


def test_fair_value_is_causal_and_deterministic() -> None:
    snaps_base = [
        MarketSnapshot(1.0, "YUBI", (BidLevel(100.00, 30.0),), (AskLevel(100.02, 10.0),)),
        MarketSnapshot(2.0, "YUBI", (BidLevel(100.04, 20.0),), (AskLevel(100.08, 20.0),)),
        MarketSnapshot(3.0, "YUBI", (BidLevel(101.00, 50.0),), (AskLevel(101.10, 5.0),)),
    ]
    snaps_alt_future = [
        snaps_base[0],
        snaps_base[1],
        MarketSnapshot(3.0, "YUBI", (BidLevel(80.00, 5.0),), (AskLevel(80.10, 50.0),)),
    ]

    def _run_prefix(snaps: list[MarketSnapshot]) -> list[tuple[float, float]]:
        proc = MarketDataProcessor(MarketDataConfig())
        fv = FairValueEstimator(FairValueConfig(sensitivity=0.05))
        out = []
        for s in snaps[:2]:
            st = proc.process(s)
            est = fv.update(st)
            assert est is not None
            out.append((est.fair_value, est.volatility))
        return out

    run1 = _run_prefix(snaps_base)
    run2 = _run_prefix(snaps_alt_future)
    run3 = _run_prefix(snaps_base)
    assert run1 == run2
    assert run1 == run3
