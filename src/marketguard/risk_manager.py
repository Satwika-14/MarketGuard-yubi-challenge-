"""Pre-quote risk evaluation, inventory caps, price boundaries, and circuit breaker."""

from __future__ import annotations

import logging
import math

from marketguard.config import RiskConfig
from marketguard.models import PortfolioState, QuoteDecision, RiskDecision

logger = logging.getLogger("marketguard.risk_manager")


class RiskManager:
    """Enforces inventory limits, per-order caps, price bands, and drawdown halts."""

    def __init__(self, config: RiskConfig) -> None:
        self._config = config

    def evaluate(
        self,
        portfolio: PortfolioState,
        mid_price: float | None,
        lot_size: float = 1.0,
    ) -> RiskDecision:
        """Evaluate whether quoting is allowed and compute side-specific size caps."""
        max_inv = self._config.max_inventory
        inv_ratio = max(-1.0, min(1.0, portfolio.inventory / max_inv))

        if portfolio.halted:
            return RiskDecision(
                allow_bid=False,
                allow_ask=False,
                max_bid_size=0.0,
                max_ask_size=0.0,
                halt_trading=True,
                halt_reason="Portfolio already halted by circuit breaker",
                inventory_ratio=inv_ratio,
                inventory=portfolio.inventory,
            )

        if (
            mid_price is None
            or not math.isfinite(mid_price)
            or mid_price < self._config.min_price
            or mid_price > self._config.max_price
        ):
            return RiskDecision(
                allow_bid=False,
                allow_ask=False,
                max_bid_size=0.0,
                max_ask_size=0.0,
                halt_trading=False,
                halt_reason="Mid price missing or outside configured price boundaries",
                inventory_ratio=inv_ratio,
                inventory=portfolio.inventory,
            )

        equity = portfolio.mark_to_market_equity(mid_price)
        peak = max(portfolio.peak_equity, equity)
        drawdown = max(0.0, peak - equity)
        if drawdown >= self._config.max_drawdown:
            portfolio.halted = True
            reason = (
                f"Drawdown circuit breaker triggered: drawdown={drawdown:.2f} "
                f">= max_drawdown={self._config.max_drawdown:.2f}"
            )
            logger.error(reason)
            return RiskDecision(
                allow_bid=False,
                allow_ask=False,
                max_bid_size=0.0,
                max_ask_size=0.0,
                halt_trading=True,
                halt_reason=reason,
                inventory_ratio=inv_ratio,
                inventory=portfolio.inventory,
            )

        bid_headroom = max(0.0, max_inv - portfolio.inventory)
        ask_headroom = max(0.0, max_inv + portfolio.inventory)

        max_bid_size = min(self._config.max_order_size, bid_headroom)
        max_ask_size = min(self._config.max_order_size, ask_headroom)

        # Taper size on the inventory-increasing side past the soft inventory threshold.
        soft = self._config.soft_inventory_ratio
        if inv_ratio > soft:
            taper = max(0.25, 1.0 - (inv_ratio - soft) / max(1e-6, 1.0 - soft))
            max_bid_size *= taper
        elif inv_ratio < -soft:
            taper = max(0.25, 1.0 - (abs(inv_ratio) - soft) / max(1e-6, 1.0 - soft))
            max_ask_size *= taper

        allow_bid = max_bid_size >= lot_size
        allow_ask = max_ask_size >= lot_size

        return RiskDecision(
            allow_bid=allow_bid,
            allow_ask=allow_ask,
            max_bid_size=max_bid_size if allow_bid else 0.0,
            max_ask_size=max_ask_size if allow_ask else 0.0,
            halt_trading=False,
            halt_reason=None,
            inventory_ratio=inv_ratio,
            inventory=portfolio.inventory,
        )

    def validate_quote(
        self,
        quote: QuoteDecision,
        mid_price: float,
        min_spread: float = 0.0,
        tick_size: float = 0.01,
        inventory: float | None = None,
    ) -> bool:
        """Enforce crossed-quote prevention, spread floors, size/inventory caps, and price bounds."""
        if not math.isfinite(mid_price) or mid_price <= 0.0:
            return False

        max_dev = self._config.max_quote_deviation_pct

        if quote.bid_price is not None:
            if (
                not math.isfinite(quote.bid_price)
                or quote.bid_price < self._config.min_price
                or quote.bid_price > self._config.max_price
            ):
                logger.warning("Bid quote %.4f outside configured price boundaries", quote.bid_price)
                return False
            if quote.bid_size <= 0.0 or quote.bid_size > self._config.max_order_size:
                logger.warning("Bid size %.4f violates order quantity bounds", quote.bid_size)
                return False
            if inventory is not None and inventory + quote.bid_size > self._config.max_inventory + 1e-9:
                logger.warning(
                    "Bid size %.4f with inventory %.4f exceeds max_inventory %.4f",
                    quote.bid_size,
                    inventory,
                    self._config.max_inventory,
                )
                return False
            if abs(quote.bid_price - mid_price) / mid_price > max_dev:
                logger.warning(
                    "Bid quote %.4f exceeds deviation limit vs mid %.4f",
                    quote.bid_price,
                    mid_price,
                )
                return False

        if quote.ask_price is not None:
            if (
                not math.isfinite(quote.ask_price)
                or quote.ask_price < self._config.min_price
                or quote.ask_price > self._config.max_price
            ):
                logger.warning("Ask quote %.4f outside configured price boundaries", quote.ask_price)
                return False
            if quote.ask_size <= 0.0 or quote.ask_size > self._config.max_order_size:
                logger.warning("Ask size %.4f violates order quantity bounds", quote.ask_size)
                return False
            if inventory is not None and inventory - quote.ask_size < -self._config.max_inventory - 1e-9:
                logger.warning(
                    "Ask size %.4f with inventory %.4f breaches -max_inventory -%.4f",
                    quote.ask_size,
                    inventory,
                    self._config.max_inventory,
                )
                return False
            if abs(quote.ask_price - mid_price) / mid_price > max_dev:
                logger.warning(
                    "Ask quote %.4f exceeds deviation limit vs mid %.4f",
                    quote.ask_price,
                    mid_price,
                )
                return False

        if quote.bid_price is not None and quote.ask_price is not None:
            spread = quote.ask_price - quote.bid_price
            required_spread = max(min_spread, tick_size)
            if spread <= 0.0 or spread + 1e-9 < required_spread:
                logger.warning(
                    "Invalid bid/ask spread %.6f < required %.6f",
                    spread,
                    required_spread,
                )
                return False

        return True
