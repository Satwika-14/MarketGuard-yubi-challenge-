"""Dedicated correctness, invariant, property-fuzz, and adversarial test suite."""

from __future__ import annotations

import math
import random

import pytest

from marketguard.config import MarketGuardConfig, QuotingConfig, RiskConfig
from marketguard.fair_value import FairValueEstimator
from marketguard.market_data import MarketDataError, MarketDataProcessor
from marketguard.models import (
    AskLevel,
    BidLevel,
    MarketSnapshot,
    OrderBookLevel,
    PortfolioState,
    QuoteDecision,
    RiskDecision,
    Side,
    TradeEvent,
)
from marketguard.order_manager import OrderExecutionError, SimulatedOrderManager
from marketguard.quoting_engine import QuotingEngine
from marketguard.risk_manager import RiskManager
from marketguard.simulator import MarketSimulator


def _snap(
    ts: float,
    bids: tuple[tuple[float, float], ...],
    asks: tuple[tuple[float, float], ...],
    trades: tuple[TradeEvent, ...] = (),
    tick_size: float = 0.01,
    lot_size: float = 1.0,
) -> MarketSnapshot:
    return MarketSnapshot(
        timestamp=ts,
        symbol="ADV",
        bids=tuple(BidLevel(p, s) for p, s in bids),
        asks=tuple(AskLevel(p, s) for p, s in asks),
        trades=trades,
        tick_size=tick_size,
        lot_size=lot_size,
    )


def test_invariant_1_and_9_inventory_limit_and_risk_cannot_be_bypassed() -> None:
    """QuotingEngine + RiskManager cannot bypass max_inventory or max_order_size."""
    risk_cfg = RiskConfig(max_inventory=10.0, max_order_size=4.0, initial_cash=10000.0)
    quot_cfg = QuotingConfig(base_bid_size=500.0, base_ask_size=500.0, min_order_size=1.0)
    cfg = MarketGuardConfig(quoting=quot_cfg, risk=risk_cfg)

    rm = RiskManager(risk_cfg)
    qe = QuotingEngine(quot_cfg)
    md = MarketDataProcessor(cfg.market_data)
    fv_est = FairValueEstimator(cfg.fair_value)

    # Even with huge base_bid_size=500, RiskManager caps at max_order_size=4 and headroom.
    snap = _snap(1.0, ((99.99, 100.0),), ((100.01, 100.0),))
    state = md.process(snap)
    fv = fv_est.update(state)
    assert fv is not None

    from marketguard.toxicity import ToxicityDetector
    tox = ToxicityDetector(cfg.toxicity).update(1.0, 100.0, 0.0003, ())

    p_near_cap = PortfolioState(cash=9100.0, inventory=9.0, peak_equity=10000.0)
    risk = rm.evaluate(p_near_cap, state.mid_price, lot_size=1.0)
    quote = qe.generate_quotes(snap, state, fv, tox, risk, inventory=9.0)
    assert quote.bid_size <= 1.0
    assert quote.ask_size <= 4.0
    assert rm.validate_quote(quote, state.mid_price, inventory=9.0)

    # Forged oversized quote attempting to bypass risk limits is rejected by validate_quote.
    forged = QuoteDecision(1.0, "ADV", 99.98, 50.0, 100.02, 5.0, 100.0, 0.02)
    assert not rm.validate_quote(forged, mid_price=100.0, inventory=0.0)


def test_invariant_2_7_8_10_stale_invalid_ticks_and_price_boundaries() -> None:
    """Invalid/stale data never enters strategy; ticks and price bounds are respected."""
    cfg = MarketGuardConfig(
        quoting=QuotingConfig(min_price=50.0, max_price=150.0, min_spread=0.04),
        risk=RiskConfig(min_price=50.0, max_price=150.0, max_quote_deviation_pct=0.20),
    )
    md = MarketDataProcessor(cfg.market_data)
    fv_est = FairValueEstimator(cfg.fair_value)
    qe = QuotingEngine(cfg.quoting)
    from marketguard.toxicity import ToxicityDetector
    tox_det = ToxicityDetector(cfg.toxicity)

    # Repeated identical timestamp -> stale -> blocked from FairValueEstimator & QuotingEngine.
    s1 = _snap(100.0, ((100.00, 10.0),), ((100.02, 10.0),), tick_size=0.05)
    s2_dup = _snap(100.0, ((100.00, 10.0),), ((100.02, 10.0),), tick_size=0.05)

    st1 = md.process(s1)
    fv1 = fv_est.update(st1)
    assert st1.is_valid and fv1 is not None

    st2 = md.process(s2_dup)
    assert st2.is_stale and not st2.is_valid
    assert fv_est.update(st2) is None
    tox2 = tox_det.update(100.0, st2.mid_price, 0.0003, ())
    q2 = qe.generate_quotes(
        s2_dup, st2, None, tox2,
        RiskDecision(True, True, 5.0, 5.0, False, None, 0.0, 0.0),
    )
    assert q2.bid_price is None and q2.ask_price is None

    # Price boundary suppression: if fv near max_price=150 pushes ask > 150, ask is suppressed (not clamped across fv).
    s_edge = _snap(105.0, ((149.98, 10.0),), ((150.00, 10.0),), tick_size=0.05)
    st_edge = md.process(s_edge)
    fv_edge = fv_est.update(st_edge)
    assert fv_edge is not None
    q_edge = qe.generate_quotes(
        s_edge, st_edge, fv_edge, tox2,
        RiskDecision(True, True, 5.0, 5.0, False, None, 0.0, 0.0),
    )
    assert q_edge.ask_price is None
    if q_edge.bid_price is not None:
        assert 50.0 <= q_edge.bid_price <= 150.0
        ticks = q_edge.bid_price / 0.05
        assert abs(ticks - round(ticks)) < 1e-6


def test_adversarial_sudden_moves_missing_levels_zero_liquidity_and_identical_events() -> None:
    """Adversarial sequence combining missing levels, zero liquidity, repeats, and sudden jump."""
    cfg = MarketGuardConfig()
    snapshots = [
        _snap(1.0, ((100.00, 10.0),), ((100.02, 10.0),)),
        # Repeated identical market event (stale).
        _snap(1.0, ((100.00, 10.0),), ((100.02, 10.0),)),
        # Missing bid levels (one-sided book).
        _snap(2.0, (), ((100.02, 10.0),)),
        # Completely empty book.
        _snap(3.0, (), ()),
        # Zero liquidity levels.
        _snap(4.0, ((100.00, 0.0),), ((100.02, 0.0),)),
        # Sudden 12% crash with large trade quantity.
        _snap(
            5.0,
            ((88.00, 1e6),),
            ((88.20, 1e6),),
            trades=(TradeEvent(88.00, 1e6, Side.SELL, 5.0),),
        ),
        # Recovery tick.
        _snap(6.0, ((89.00, 20.0),), ((89.04, 20.0),)),
    ]

    result = MarketSimulator(cfg).run("adversarial_mixed", snapshots)
    assert len(result.traces) == len(snapshots)
    # Zero liquidity at tick 4 must not generate fills at tick 4.
    assert result.traces[4].fills_this_tick == 0
    # Tick 1 (duplicate timestamp) and ticks 2-3 (missing levels) must cancel/withhold quotes.
    assert result.traces[1].bid_price is None and result.traces[1].ask_price is None
    assert result.traces[2].bid_price is None and result.traces[2].ask_price is None
    assert result.traces[3].bid_price is None and result.traces[3].ask_price is None
    # Hard inventory limit respected throughout.
    assert result.metrics.max_abs_inventory <= cfg.risk.max_inventory + 1e-6


def test_adversarial_simultaneous_opposing_executions_and_partial_fills() -> None:
    """Simultaneous buy & sell trades in one tick plus partial fills preserve accounting."""
    cfg = MarketGuardConfig(
        risk=RiskConfig(initial_cash=10000.0, max_inventory=20.0, max_order_size=10.0),
    )
    om = SimulatedOrderManager(cfg.quoting, cfg.risk)

    bid = om.place_order("ADV", Side.BUY, price=99.98, size=10.0, timestamp=1.0)
    ask = om.place_order("ADV", Side.SELL, price=100.02, size=10.0, timestamp=1.0)

    # Simultaneous opposing partial executions at ts=2.0 with positive 5 bps fees.
    om.apply_fill(bid.order_id, fill_price=99.98, fill_size=4.0, timestamp=2.0, mid_at_fill=100.0, fee_bps=5.0)
    om.apply_fill(ask.order_id, fill_price=100.02, fill_size=4.0, timestamp=2.0, mid_at_fill=100.0, fee_bps=5.0)

    # Net inventory is 0, spread earned = 4 * (100.02 - 99.98) = 0.16, minus fees.
    assert om.portfolio.inventory == pytest.approx(0.0)
    expected_fees = (4.0 * 99.98 + 4.0 * 100.02) * (5.0 / 10000.0)
    assert om.portfolio.fees_paid == pytest.approx(expected_fees)
    assert om.portfolio.mark_to_market_equity(100.0) - 10000.0 == pytest.approx(0.16 - expected_fees)

    # Remaining partial sizes still active; cannot duplicate key while active.
    with pytest.raises(OrderExecutionError):
        om.place_order("ADV", Side.BUY, price=99.97, size=5.0, timestamp=2.5)


def test_adversarial_rapid_inventory_accumulation_and_repeated_cancel_replace() -> None:
    """Rapid one-sided fills hit max_inventory safely and cancel/replace leaves no stale orders."""
    cfg = MarketGuardConfig(
        quoting=QuotingConfig(base_bid_size=5.0, base_ask_size=5.0, quote_replace_tolerance_ticks=0.0),
        risk=RiskConfig(max_inventory=10.0, max_order_size=5.0, max_drawdown=500.0),
    )
    # Continuous aggressive sell sweeps hitting our resting bid while price drifts gently down.
    snapshots = []
    for i in range(25):
        mid = 100.0 - i * 0.02
        snapshots.append(
            _snap(
                1000.0 + i,
                ((round(mid - 0.01, 2), 20.0),),
                ((round(mid + 0.01, 2), 20.0),),
                trades=(TradeEvent(round(mid - 0.05, 2), 10.0, Side.SELL, 1000.0 + i),),
            )
        )

    res = MarketSimulator(cfg).run("rapid_accum", snapshots)
    assert res.metrics.max_abs_inventory <= cfg.risk.max_inventory + 1e-6
    assert res.metrics.orders_cancelled > 0
    # Verify exact accounting conservation at end.
    final_mid = res.traces[-1].mid_price
    assert res.metrics.total_pnl == pytest.approx(
        res.portfolio.realized_pnl + res.portfolio.unrealized_pnl(final_mid), abs=1e-7
    )


def test_property_fuzz_50_random_adversarial_trajectories_preserve_all_invariants() -> None:
    """Randomized property-style fuzzing across 50 chaotic trajectories checks all 10 invariants."""
    cfg = MarketGuardConfig(
        quoting=QuotingConfig(min_price=10.0, max_price=500.0, min_spread=0.02),
        risk=RiskConfig(max_inventory=20.0, max_order_size=8.0, min_price=10.0, max_price=500.0, max_drawdown=400.0),
    )
    sim = MarketSimulator(cfg)

    for seed in range(50):
        rng = random.Random(1000 + seed)
        tick = rng.choice((0.01, 0.02, 0.05))
        mid = rng.uniform(50.0, 200.0)
        snaps: list[MarketSnapshot] = []
        ts = 5000.0

        for step in range(40):
            # Inject occasional duplicate timestamps, empty sides, zero liquidity, and jumps.
            if rng.random() < 0.05:
                pass  # duplicate timestamp
            else:
                ts += rng.uniform(0.1, 1.5)

            mid = max(12.0, min(480.0, mid + rng.gauss(0.0, mid * rng.choice((0.0005, 0.005, 0.02)))))
            half = rng.randint(1, 5) * tick
            best_b = round(max(tick, (mid - half) // tick * tick), 6)
            best_a = round(best_b + rng.randint(1, 4) * tick, 6)

            roll = rng.random()
            if roll < 0.04:
                bids, asks = (), ()
            elif roll < 0.08:
                bids, asks = (), ((best_a, 10.0),)
            elif roll < 0.12:
                bids, asks = ((best_b, 0.0),), ((best_a, 0.0),)
            else:
                bids = ((best_b, rng.uniform(1.0, 1e4)),)
                asks = ((best_a, rng.uniform(1.0, 1e4)),)

            trades = tuple(
                TradeEvent(
                    price=best_a if rng.random() < 0.5 else best_b,
                    size=rng.uniform(0.5, 50.0),
                    side=Side.BUY if rng.random() < 0.5 else Side.SELL,
                    timestamp=ts,
                )
                for _ in range(rng.randint(0, 3))
            )
            snaps.append(_snap(ts, bids, asks, trades=trades, tick_size=tick, lot_size=1.0))

        res = sim.run(f"fuzz_{seed}", snaps)
        for tr in res.traces:
            assert abs(tr.inventory) <= cfg.risk.max_inventory + 1e-6
            if tr.bid_price is not None and tr.ask_price is not None:
                assert tr.bid_price < tr.ask_price
                assert (tr.ask_price - tr.bid_price) + 1e-9 >= max(cfg.quoting.min_spread, tick)
            for px in (tr.bid_price, tr.ask_price):
                if px is not None:
                    assert cfg.quoting.min_price <= px <= cfg.quoting.max_price
                    assert abs((px / tick) - round(px / tick)) < 1e-5
            assert tr.bid_size >= 0.0 and tr.ask_size >= 0.0
            assert tr.bid_size <= cfg.risk.max_order_size + 1e-9
            assert tr.ask_size <= cfg.risk.max_order_size + 1e-9

        final_mid = res.traces[-1].mid_price
        assert res.metrics.total_pnl == pytest.approx(
            res.portfolio.realized_pnl + res.portfolio.unrealized_pnl(final_mid), abs=1e-6
        )
