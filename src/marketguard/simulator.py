"""Adversarial market simulator, configurable stochastic regimes, and replay runner."""

from __future__ import annotations

import logging
import math
import random
import time
from dataclasses import dataclass

from marketguard.config import MarketGuardConfig
from marketguard.fair_value import FairValueEstimator
from marketguard.market_data import MarketDataProcessor
from marketguard.metrics import PerformanceMetrics, compute_metrics
from marketguard.models import (
    Fill,
    MarketSnapshot,
    OrderBookLevel,
    PortfolioState,
    Side,
    TickTrace,
    TradeEvent,
)
from marketguard.order_manager import SimulatedOrderManager
from marketguard.quoting_engine import QuotingEngine
from marketguard.risk_manager import RiskManager
from marketguard.toxicity import ToxicityDetector

logger = logging.getLogger("marketguard.simulator")

SCENARIO_NAMES: tuple[str, ...] = (
    "normal_balanced_market",
    "high_volatility_market",
    "aggressive_informed_buyer",
    "aggressive_informed_seller",
    "sudden_market_shock",
    "competing_market_making_agents",
)

_SCENARIO_ALIASES: dict[str, str] = {
    "calm_mean_reverting": "normal_balanced_market",
    "toxic_informed_sweep": "aggressive_informed_buyer",
    "flash_crash_recovery": "sudden_market_shock",
    "latency_arbitrage_burst": "high_volatility_market",
}


@dataclass(frozen=True)
class ScenarioParameters:
    """Configurable stochastic market generation parameters for out-of-sample testing."""

    initial_mid: float | None = None
    volatility_scale: float = 1.0
    trade_intensity_scale: float = 1.0
    depth_scale: float = 1.0


@dataclass(frozen=True)
class SimulationResult:
    """Complete output of a single MarketGuard simulation or replay run."""

    scenario_name: str
    portfolio: PortfolioState
    traces: list[TickTrace]
    metrics: PerformanceMetrics


def generate_synthetic_scenario(
    scenario_name: str,
    config: MarketGuardConfig,
    num_ticks: int | None = None,
    seed: int | None = None,
    params: ScenarioParameters | None = None,
) -> list[MarketSnapshot]:
    """Generate deterministic stochastic market snapshots for a named adversarial regime."""
    canonical_name = _SCENARIO_ALIASES.get(scenario_name, scenario_name)
    if canonical_name not in SCENARIO_NAMES:
        raise ValueError(
            f"Unknown scenario '{scenario_name}'. Expected one of: {SCENARIO_NAMES}"
        )

    sim_cfg = config.simulation
    n_ticks = num_ticks or sim_cfg.default_ticks
    rng = random.Random(sim_cfg.seed if seed is None else seed)
    p = params or ScenarioParameters()

    tick_size = sim_cfg.tick_size
    lot_size = sim_cfg.lot_size
    anchor = p.initial_mid if p.initial_mid is not None else sim_cfg.initial_mid_price
    mid = anchor
    snapshots: list[MarketSnapshot] = []

    for idx in range(n_ticks):
        ts = 1700000000.0 + idx * 0.5
        progress = idx / max(1, n_ticks - 1)

        if canonical_name == "normal_balanced_market":
            drift = 0.08 * (anchor - mid)
            sigma = 0.03 * p.volatility_scale
            spread_ticks = 2
            buy_prob = 0.50
            n_trades = rng.randint(1, 3)
            depth_mult = 1.0 * p.depth_scale
        elif canonical_name == "high_volatility_market":
            drift = 0.04 * (anchor - mid) + rng.choice((-1.0, 1.0)) * 0.03 * p.volatility_scale
            sigma = 0.095 * p.volatility_scale
            spread_ticks = rng.choice((3, 4, 5))
            buy_prob = 0.50 + rng.uniform(-0.15, 0.15)
            n_trades = rng.randint(2, 4)
            depth_mult = 0.70 * p.depth_scale
        elif canonical_name == "aggressive_informed_buyer":
            in_wave = 0.20 <= progress < 0.75
            drift = (0.065 if in_wave else 0.03 * (anchor - mid))
            sigma = (0.045 if in_wave else 0.025) * p.volatility_scale
            spread_ticks = 3 if in_wave else 2
            buy_prob = 0.88 if in_wave else 0.50
            n_trades = 3 if in_wave else 1
            depth_mult = (0.65 if in_wave else 1.0) * p.depth_scale
        elif canonical_name == "aggressive_informed_seller":
            in_wave = 0.20 <= progress < 0.75
            drift = (-0.065 if in_wave else 0.03 * (anchor - mid))
            sigma = (0.045 if in_wave else 0.025) * p.volatility_scale
            spread_ticks = 3 if in_wave else 2
            buy_prob = 0.12 if in_wave else 0.50
            n_trades = 3 if in_wave else 1
            depth_mult = (0.65 if in_wave else 1.0) * p.depth_scale
        elif canonical_name == "sudden_market_shock":
            if 0.30 <= progress < 0.40:
                drift = -0.28
                sigma = 0.11 * p.volatility_scale
                spread_ticks = 6
                buy_prob = 0.10
                n_trades = 4
                depth_mult = 0.30 * p.depth_scale
            elif 0.40 <= progress < 0.62:
                drift = 0.10
                sigma = 0.06 * p.volatility_scale
                spread_ticks = 4
                buy_prob = 0.70
                n_trades = 2
                depth_mult = 0.60 * p.depth_scale
            else:
                drift = 0.05 * (anchor - mid)
                sigma = 0.025 * p.volatility_scale
                spread_ticks = 2
                buy_prob = 0.50
                n_trades = 1
                depth_mult = 1.0 * p.depth_scale
        else:  # competing_market_making_agents
            # Competing MMs keep external BBO tight (1-2 ticks) with deeper queues.
            drift = 0.06 * (anchor - mid)
            sigma = 0.03 * p.volatility_scale
            spread_ticks = 1 if (idx % 3 != 0) else 2
            buy_prob = 0.50 + (0.20 if (idx % 17 in (4, 5)) else 0.0)
            n_trades = rng.randint(2, 4)
            depth_mult = 1.6 * p.depth_scale

        n_trades = max(1, int(round(n_trades * p.trade_intensity_scale)))
        mid = max(tick_size * 20.0, mid + drift + rng.gauss(0.0, sigma))
        half_spread = 0.5 * spread_ticks * tick_size
        best_bid = max(tick_size, round((mid - half_spread) / tick_size) * tick_size)
        best_ask = max(best_bid + tick_size, round((mid + half_spread) / tick_size) * tick_size)

        skew = buy_prob - 0.5
        bids: list[OrderBookLevel] = []
        asks: list[OrderBookLevel] = []
        for lvl in range(3):
            b_px = round(max(tick_size, best_bid - lvl * tick_size), 6)
            a_px = round(best_ask + lvl * tick_size, 6)
            b_sz = max(
                lot_size,
                round(depth_mult * (22.0 * (1.0 + 0.75 * skew) / (lvl + 1) + rng.uniform(1.0, 5.0)), 1),
            )
            a_sz = max(
                lot_size,
                round(depth_mult * (22.0 * (1.0 - 0.75 * skew) / (lvl + 1) + rng.uniform(1.0, 5.0)), 1),
            )
            bids.append(OrderBookLevel(price=b_px, size=b_sz))
            asks.append(OrderBookLevel(price=a_px, size=a_sz))

        trades: list[TradeEvent] = []
        for _ in range(n_trades):
            side = Side.BUY if rng.random() < buy_prob else Side.SELL
            px = best_ask if side is Side.BUY else best_bid
            sz = float(rng.randint(1, 5)) * lot_size
            trades.append(TradeEvent(price=px, size=sz, side=side, timestamp=ts))

        snapshots.append(
            MarketSnapshot(
                timestamp=ts,
                symbol="YUBI-SIM",
                bids=tuple(bids),
                asks=tuple(asks),
                trades=tuple(trades),
                tick_size=tick_size,
                lot_size=lot_size,
            )
        )
    return snapshots


class MarketSimulator:
    """Runs MarketGuard end-to-end across replayed or synthetic scenarios."""

    def __init__(self, config: MarketGuardConfig) -> None:
        self._config = config
        self._md = MarketDataProcessor(config.market_data)
        self._fv = FairValueEstimator(config.fair_value)
        self._tox = ToxicityDetector(config.toxicity)
        self._risk = RiskManager(config.risk)
        self._quoter = QuotingEngine(config.quoting)
        self._orders = SimulatedOrderManager(config.quoting, config.risk)

    def run(
        self,
        scenario_name: str,
        snapshots: list[MarketSnapshot],
        split: str = "in_sample",
    ) -> SimulationResult:
        """Execute deterministic tick-by-tick market-making simulation."""
        if not snapshots:
            raise ValueError("Cannot run simulation with empty snapshots list")

        self._md.reset()
        self._fv.reset()
        self._tox.reset()
        self._orders.reset()

        start_time = time.perf_counter()
        traces: list[TickTrace] = []
        last_valid_mid = (
            snapshots[0].bids[0].price
            if snapshots[0].bids
            else self._config.simulation.initial_mid_price
        )

        for idx, snap in enumerate(snapshots):
            book = self._md.process(snap)
            fv = self._fv.update(book)
            current_mid = book.mid_price if book.mid_price is not None else last_valid_mid
            if book.mid_price is not None:
                last_valid_mid = book.mid_price

            tox = self._tox.update(
                timestamp=snap.timestamp,
                mid_price=book.mid_price,
                volatility=fv.volatility if fv is not None else self._fv.current_volatility,
                trades=snap.trades,
            )

            risk_decision = self._risk.evaluate(
                portfolio=self._orders.portfolio,
                mid_price=book.mid_price,
                lot_size=snap.lot_size,
            )

            toxicity_response = self._tox.recommend_response(tox)

            quote = self._quoter.generate_quotes(
                snapshot=snap,
                book=book,
                fair_value=fv,
                toxicity=tox,
                risk=risk_decision,
                inventory=self._orders.portfolio.inventory,
                toxicity_response=toxicity_response,
            )

            if risk_decision.halt_trading:
                self._orders.cancel_all(snap.timestamp)
            elif book.mid_price is not None and not self._risk.validate_quote(
                quote,
                book.mid_price,
                min_spread=self._config.quoting.min_spread,
                tick_size=snap.tick_size,
                inventory=self._orders.portfolio.inventory,
            ):
                self._orders.cancel_all(snap.timestamp)
            else:
                self._orders.sync_quotes(quote, snap.tick_size)

            # Match against next snapshot's opposing trades & available liquidity.
            next_snap = snapshots[idx + 1] if idx + 1 < len(snapshots) else snap
            fills = self._match_resting_orders(next_snap, current_mid)
            if fills:
                self._tox.record_fills(fills)

            equity = self._orders.portfolio.mark_to_market_equity(current_mid)
            self._orders.portfolio.peak_equity = max(self._orders.portfolio.peak_equity, equity)
            drawdown = max(0.0, self._orders.portfolio.peak_equity - equity)
            pnl = equity - self._config.risk.initial_cash

            traces.append(
                TickTrace(
                    timestamp=snap.timestamp,
                    mid_price=current_mid,
                    fair_value=fv.fair_value if fv is not None else current_mid,
                    bid_price=quote.bid_price,
                    ask_price=quote.ask_price,
                    bid_size=quote.bid_size,
                    ask_size=quote.ask_size,
                    inventory=self._orders.portfolio.inventory,
                    equity=equity,
                    pnl=pnl,
                    drawdown=drawdown,
                    toxicity_score=tox.score,
                    toxicity_regime=tox.regime.value,
                    volatility=fv.volatility if fv is not None else self._fv.current_volatility,
                    obi=book.obi,
                    halted=self._orders.portfolio.halted,
                    fills_this_tick=len(fills),
                )
            )

        elapsed = time.perf_counter() - start_time
        metrics = compute_metrics(
            scenario_name=scenario_name,
            traces=traces,
            portfolio=self._orders.portfolio,
            initial_cash=self._config.risk.initial_cash,
            runtime_seconds=elapsed,
            markout_horizon=self._config.toxicity.markout_horizon,
            orders_placed=self._orders.orders_placed,
            orders_modified=self._orders.orders_modified,
            orders_cancelled=self._orders.orders_cancelled,
            split=split,
        )
        logger.info(
            "Completed simulation",
            extra={
                "structured": {
                    "scenario": scenario_name,
                    "split": split,
                    "ticks": metrics.ticks_processed,
                    "net_pnl": round(metrics.total_pnl, 4),
                    "gross_pnl": round(metrics.gross_pnl, 4),
                    "max_dd": round(metrics.max_drawdown, 4),
                    "fills": metrics.fill_count,
                }
            },
        )
        return SimulationResult(
            scenario_name=scenario_name,
            portfolio=self._orders.portfolio,
            traces=traces,
            metrics=metrics,
        )

    def _match_resting_orders(self, market_snap: MarketSnapshot, current_mid: float) -> list[Fill]:
        """Match resting maker quotes against opposing trades and available book liquidity."""
        fills: list[Fill] = []
        fee_bps = self._config.simulation.maker_fee_bps

        best_bid_lvl = market_snap.bids[0] if market_snap.bids else None
        best_ask_lvl = market_snap.asks[0] if market_snap.asks else None
        best_bid = best_bid_lvl.price if best_bid_lvl else None
        best_ask = best_ask_lvl.price if best_ask_lvl else None
        next_mid = (
            0.5 * (best_bid + best_ask)
            if (best_bid is not None and best_ask is not None)
            else current_mid
        )

        # 1. Opposing market trades hitting our resting quotes, capped by trade liquidity.
        for trade in market_snap.trades:
            remaining_trade_liq = trade.size

            bid_ord = self._orders.active_bid
            if (
                remaining_trade_liq > 1e-9
                and bid_ord is not None
                and bid_ord.is_active
                and trade.side is Side.SELL
                and trade.price <= bid_ord.price + 1e-9
            ):
                qty = min(bid_ord.remaining_size, remaining_trade_liq)
                if qty > 0.0:
                    fills.append(
                        self._orders.apply_fill(
                            order_id=bid_ord.order_id,
                            fill_price=bid_ord.price,
                            fill_size=qty,
                            timestamp=trade.timestamp,
                            mid_at_fill=next_mid,
                            fee_bps=fee_bps,
                        )
                    )
                    remaining_trade_liq -= qty

            ask_ord = self._orders.active_ask
            if (
                remaining_trade_liq > 1e-9
                and ask_ord is not None
                and ask_ord.is_active
                and trade.side is Side.BUY
                and trade.price >= ask_ord.price - 1e-9
            ):
                qty = min(ask_ord.remaining_size, remaining_trade_liq)
                if qty > 0.0:
                    fills.append(
                        self._orders.apply_fill(
                            order_id=ask_ord.order_id,
                            fill_price=ask_ord.price,
                            fill_size=qty,
                            timestamp=trade.timestamp,
                            mid_at_fill=next_mid,
                            fee_bps=fee_bps,
                        )
                    )

        # 2. Crossed external BBO sniping, capped by available top-of-book opposing liquidity.
        bid_ord = self._orders.active_bid
        if (
            bid_ord is not None
            and bid_ord.is_active
            and best_ask_lvl is not None
            and best_ask_lvl.price < bid_ord.price - 1e-9
        ):
            qty = min(bid_ord.remaining_size, best_ask_lvl.size)
            if qty > 0.0:
                fills.append(
                    self._orders.apply_fill(
                        order_id=bid_ord.order_id,
                        fill_price=bid_ord.price,
                        fill_size=qty,
                        timestamp=market_snap.timestamp,
                        mid_at_fill=next_mid,
                        fee_bps=fee_bps,
                    )
                )

        ask_ord = self._orders.active_ask
        if (
            ask_ord is not None
            and ask_ord.is_active
            and best_bid_lvl is not None
            and best_bid_lvl.price > ask_ord.price + 1e-9
        ):
            qty = min(ask_ord.remaining_size, best_bid_lvl.size)
            if qty > 0.0:
                fills.append(
                    self._orders.apply_fill(
                        order_id=ask_ord.order_id,
                        fill_price=ask_ord.price,
                        fill_size=qty,
                        timestamp=market_snap.timestamp,
                        mid_at_fill=next_mid,
                        fee_bps=fee_bps,
                    )
                )

        return fills
