"""Causal fair value estimation and EWMA return volatility tracking."""

from __future__ import annotations

import logging
import math

from marketguard.config import FairValueConfig
from marketguard.models import FairValueEstimate, MarketState

logger = logging.getLogger("marketguard.fair_value")


class FairValueEstimator:
    """Estimates fair value from market midpoint and order-book imbalance.

    Formula:
        imbalance = (bid_volume - ask_volume) / (bid_volume + ask_volume)
        fair_value = mid_price + sensitivity * imbalance

    Strictly causal: relies only on the current validated MarketState and prior
    midpoints (never future snapshots) and is fully deterministic.
    """

    def __init__(self, config: FairValueConfig) -> None:
        self._config = config
        self._prev_mid: float | None = None
        self._ewma_var: float = config.initial_vol ** 2

    @property
    def current_volatility(self) -> float:
        """Latest clamped EWMA log-return volatility."""
        vol = math.sqrt(max(0.0, self._ewma_var))
        return max(self._config.min_vol, min(self._config.max_vol, vol))

    def reset(self) -> None:
        """Reset internal causal state between independent runs."""
        self._prev_mid = None
        self._ewma_var = self._config.initial_vol ** 2

    def update(self, state: MarketState) -> FairValueEstimate | None:
        """Estimate fair value from a validated MarketState.

        Rejects invalid, empty, one-sided, crossed, or stale market states by
        returning None so downstream strategy modules do not quote on corrupt data.
        """
        if not state.is_valid or state.mid_price is None or state.microprice is None:
            logger.warning(
                "Blocked invalid MarketState from fair value estimation (reason=%s)",
                state.invalid_reason,
            )
            return None

        mid = state.mid_price
        if not math.isfinite(mid) or mid <= 0.0:
            logger.warning("Blocked non-positive/non-finite mid_price=%.6f", mid)
            return None

        if self._prev_mid is not None and self._prev_mid > 0.0:
            log_ret = math.log(mid / self._prev_mid)
            alpha = self._config.ewma_alpha
            raw_var = alpha * (log_ret ** 2) + (1.0 - alpha) * self._ewma_var
            min_var = self._config.min_vol ** 2
            max_var = self._config.max_vol ** 2
            self._ewma_var = max(min_var, min(max_var, raw_var))

        self._prev_mid = mid
        vol = self.current_volatility

        # Handle zero total volume safely (state.imbalance is already 0.0 in that case).
        total_vol = state.bid_volume + state.ask_volume
        imbalance = state.imbalance if total_vol > 0.0 else 0.0

        obi_adjustment = self._config.sensitivity * imbalance
        fair_value = max(1e-6, mid + obi_adjustment)

        logger.debug(
            "Estimated fair value",
            extra={
                "structured": {
                    "ts": state.timestamp,
                    "mid": mid,
                    "imbalance": round(imbalance, 6),
                    "fair_value": round(fair_value, 6),
                }
            },
        )

        return FairValueEstimate(
            timestamp=state.timestamp,
            fair_value=fair_value,
            mid_price=mid,
            microprice=state.microprice,
            volatility=vol,
            obi_adjustment=obi_adjustment,
        )
