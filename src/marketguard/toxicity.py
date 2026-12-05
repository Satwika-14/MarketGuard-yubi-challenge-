"""Rolling realized volatility and toxic order-flow detection."""

from __future__ import annotations

import logging
import math
from collections import deque
from dataclasses import dataclass

from marketguard.config import ToxicityConfig
from marketguard.market_data import summarize_trade_flow
from marketguard.models import Fill, ToxicityRegime, ToxicitySignal, TradeEvent

logger = logging.getLogger("marketguard.toxicity")


@dataclass(frozen=True)
class _PendingMarkout:
    fill: Fill
    ticks_remaining: int


@dataclass(frozen=True)
class ToxicityResponse:
    """Actionable quoting adjustment derived from observable flow and volatility metrics."""

    regime: ToxicityRegime
    spread_multiplier: float
    size_multiplier: float
    allow_bid: bool
    allow_ask: bool
    realized_volatility: float
    short_term_move: float
    reason: str


class RollingVolatilityEstimator:
    """Causal, bounded-memory rolling realized log-return volatility estimator."""

    def __init__(self, window: int = 20) -> None:
        if window < 2:
            raise ValueError("RollingVolatilityEstimator window must be >= 2")
        self._window = window
        self._returns: deque[float] = deque(maxlen=window)
        self._prev_mid: float | None = None

    @property
    def observation_count(self) -> int:
        """Number of return observations currently retained in the window."""
        return len(self._returns)

    def reset(self) -> None:
        """Clear stored returns and previous midpoint."""
        self._returns.clear()
        self._prev_mid = None

    def update(self, mid_price: float | None) -> float:
        """Update with a new valid midpoint and return rolling sample volatility.

        Returns 0.0 safely when observations are insufficient (< 2 returns) or
        when the series is completely flat. Never reads future prices.
        """
        if mid_price is None or not math.isfinite(mid_price) or mid_price <= 0.0:
            return self.current_volatility

        if self._prev_mid is not None and self._prev_mid > 0.0:
            log_ret = math.log(mid_price / self._prev_mid)
            self._returns.append(log_ret)

        self._prev_mid = mid_price
        return self.current_volatility

    @property
    def current_volatility(self) -> float:
        """Sample standard deviation of retained log returns (0.0 if < 2 returns)."""
        n = len(self._returns)
        if n < 2:
            return 0.0
        mean_ret = sum(self._returns) / n
        var = sum((r - mean_ret) ** 2 for r in self._returns) / (n - 1)
        return math.sqrt(max(0.0, var))


class ToxicityDetector:
    """Detects adverse-selection conditions from observable flow, moves, and markouts.

    Note: This detector measures observable statistical imbalances, price moves,
    and post-fill drift; it does not infer or claim knowledge of trader intentions.
    """

    def __init__(self, config: ToxicityConfig) -> None:
        self._config = config
        self._trade_buckets: deque[tuple[float, float]] = deque(maxlen=config.trade_window)
        self._recent_mids: deque[float] = deque(maxlen=config.price_window)
        self._volatility_estimator = RollingVolatilityEstimator(window=config.volatility_window)
        self._pending_markouts: deque[_PendingMarkout] = deque(maxlen=config.markout_window * 4)
        self._markout_adverse_flags: deque[float] = deque(maxlen=config.markout_window)
        self._last_realized_vol: float = 0.0
        self._last_short_term_move: float = 0.0

    @property
    def realized_volatility(self) -> float:
        """Latest causal rolling realized volatility."""
        return self._last_realized_vol

    @property
    def short_term_move(self) -> float:
        """Latest absolute short-term price move fraction."""
        return self._last_short_term_move

    def reset(self) -> None:
        """Reset all bounded rolling windows between independent runs."""
        self._trade_buckets.clear()
        self._recent_mids.clear()
        self._volatility_estimator.reset()
        self._pending_markouts.clear()
        self._markout_adverse_flags.clear()
        self._last_realized_vol = 0.0
        self._last_short_term_move = 0.0

    def record_fills(self, fills: list[Fill]) -> None:
        """Queue agent fills to evaluate post-trade markout after markout_horizon ticks."""
        for fill in fills:
            self._pending_markouts.append(
                _PendingMarkout(fill=fill, ticks_remaining=self._config.markout_horizon)
            )

    def update(
        self,
        timestamp: float,
        mid_price: float | None,
        volatility: float,
        trades: tuple[TradeEvent, ...],
    ) -> ToxicitySignal:
        """Update bounded rolling windows and compute normalized toxicity score in [0, 1]."""
        buy_tick, sell_tick, _ = summarize_trade_flow(trades)
        if buy_tick > 0.0 or sell_tick > 0.0:
            self._trade_buckets.append((buy_tick, sell_tick))

        prev_realized_vol = self._last_realized_vol
        if mid_price is not None and math.isfinite(mid_price) and mid_price > 0.0:
            self._advance_markouts(mid_price)
            self._recent_mids.append(mid_price)

        buy_vol = sum(b for b, _ in self._trade_buckets)
        sell_vol = sum(s for _, s in self._trade_buckets)
        total_vol = buy_vol + sell_vol
        if total_vol > 0.0:
            directional_bias = max(-1.0, min(1.0, (buy_vol - sell_vol) / total_vol))
            trade_imbalance = abs(directional_bias)
        else:
            directional_bias = 0.0
            trade_imbalance = 0.0

        adverse_rate = (
            sum(self._markout_adverse_flags) / len(self._markout_adverse_flags)
            if self._markout_adverse_flags
            else 0.0
        )

        # Short-term price movement: compare move against pre-tick volatility before updating it.
        jump_shock = 0.0
        short_move = 0.0
        if len(self._recent_mids) >= 2:
            latest = self._recent_mids[-1]
            prev = self._recent_mids[-2]
            oldest = self._recent_mids[0]
            tick_ret = abs(math.log(latest / prev)) if prev > 0.0 else 0.0
            window_ret = abs(math.log(latest / oldest)) if oldest > 0.0 else 0.0
            short_move = max(tick_ret, window_ret)

            eff_vol = max(
                volatility if math.isfinite(volatility) else 0.0,
                prev_realized_vol,
                self._config.min_vol_floor,
            )
            # Combine single-tick z-shock and multi-tick drift shock.
            tick_shock = tick_ret / (self._config.jump_z_scale * eff_vol)
            window_shock = window_ret / (self._config.jump_z_scale * eff_vol * math.sqrt(len(self._recent_mids)))
            jump_shock = min(1.0, max(tick_shock, window_shock))

            # If trade feed is missing during a sharp move, reflect observable move direction.
            if total_vol == 0.0 and jump_shock > 0.25 and latest != oldest:
                directional_bias = 1.0 if latest > oldest else -1.0

        if mid_price is not None and math.isfinite(mid_price) and mid_price > 0.0:
            self._last_realized_vol = self._volatility_estimator.update(mid_price)

        self._last_short_term_move = short_move

        raw_score = (
            self._config.weight_trade_imbalance * trade_imbalance
            + self._config.weight_adverse_markout * adverse_rate
            + self._config.weight_jump_shock * jump_shock
        )
        score = max(0.0, min(1.0, raw_score))

        if score >= self._config.toxic_threshold:
            regime = ToxicityRegime.TOXIC
        elif score >= self._config.elevated_threshold:
            regime = ToxicityRegime.ELEVATED
        else:
            regime = ToxicityRegime.NORMAL

        if regime is not ToxicityRegime.NORMAL:
            logger.info(
                "Elevated market flow conditions",
                extra={
                    "structured": {
                        "ts": timestamp,
                        "score": round(score, 4),
                        "regime": regime.value,
                        "trade_imbalance": round(trade_imbalance, 4),
                        "jump_shock": round(jump_shock, 4),
                        "realized_vol": round(self._last_realized_vol, 6),
                    }
                },
            )

        return ToxicitySignal(
            timestamp=timestamp,
            score=score,
            regime=regime,
            trade_imbalance=trade_imbalance,
            adverse_markout_rate=adverse_rate,
            jump_shock=jump_shock,
            directional_bias=directional_bias,
        )

    def recommend_response(self, signal: ToxicitySignal) -> ToxicityResponse:
        """Translate a ToxicitySignal into spread, size, and side-gating controls."""
        cfg = self._config
        if signal.regime is ToxicityRegime.NORMAL:
            return ToxicityResponse(
                regime=signal.regime,
                spread_multiplier=1.0,
                size_multiplier=1.0,
                allow_bid=True,
                allow_ask=True,
                realized_volatility=self._last_realized_vol,
                short_term_move=self._last_short_term_move,
                reason="low_toxicity: normal quoting",
            )

        if signal.regime is ToxicityRegime.ELEVATED:
            return ToxicityResponse(
                regime=signal.regime,
                spread_multiplier=cfg.moderate_spread_multiplier,
                size_multiplier=cfg.moderate_size_multiplier,
                allow_bid=True,
                allow_ask=True,
                realized_volatility=self._last_realized_vol,
                short_term_move=self._last_short_term_move,
                reason="moderate_toxicity: widen spreads and reduce order sizes",
            )

        # High toxicity: heavily widen spreads, reduce size, and pause quoting on exposed side.
        allow_bid = True
        allow_ask = True
        if signal.directional_bias >= cfg.directional_halt_bias:
            allow_ask = False
            side_note = "pausing ask side during sustained upward buy-flow pressure"
        elif signal.directional_bias <= -cfg.directional_halt_bias:
            allow_bid = False
            side_note = "pausing bid side during sustained downward sell-flow pressure"
        else:
            allow_bid = False
            allow_ask = False
            side_note = "pausing both sides during non-directional volatility shock"

        return ToxicityResponse(
            regime=signal.regime,
            spread_multiplier=cfg.high_spread_multiplier,
            size_multiplier=cfg.high_size_multiplier,
            allow_bid=allow_bid,
            allow_ask=allow_ask,
            realized_volatility=self._last_realized_vol,
            short_term_move=self._last_short_term_move,
            reason=f"high_toxicity: {side_note}",
        )

    def assess(
        self,
        timestamp: float,
        mid_price: float | None,
        volatility: float,
        trades: tuple[TradeEvent, ...],
    ) -> tuple[ToxicitySignal, ToxicityResponse]:
        """Convenience method returning both ToxicitySignal and ToxicityResponse."""
        signal = self.update(timestamp, mid_price, volatility, trades)
        return signal, self.recommend_response(signal)

    def _advance_markouts(self, current_mid: float) -> None:
        remaining_items: deque[_PendingMarkout] = deque(maxlen=self._pending_markouts.maxlen)
        for item in self._pending_markouts:
            ticks_left = item.ticks_remaining - 1
            if ticks_left <= 0:
                markout = item.fill.side.sign * (current_mid - item.fill.price)
                self._markout_adverse_flags.append(1.0 if markout < 0.0 else 0.0)
            else:
                remaining_items.append(_PendingMarkout(fill=item.fill, ticks_remaining=ticks_left))
        self._pending_markouts = remaining_items
