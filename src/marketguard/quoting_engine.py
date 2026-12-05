"""Pure inventory-aware and toxicity-adjusted dynamic quoting strategy."""

from __future__ import annotations

import logging
import math

from marketguard.config import QuotingConfig
from marketguard.models import (
    FairValueEstimate,
    MarketSnapshot,
    MarketState,
    QuoteDecision,
    RiskDecision,
    ToxicitySignal,
)
from marketguard.toxicity import ToxicityResponse

logger = logging.getLogger("marketguard.quoting_engine")


def _floor_to_tick(price: float, tick_size: float) -> float:
    return round(math.floor((price / tick_size) + 1e-9) * tick_size, 8)


def _ceil_to_tick(price: float, tick_size: float) -> float:
    return round(math.ceil((price / tick_size) - 1e-9) * tick_size, 8)


def _round_lot(size: float, lot_size: float) -> float:
    if size < lot_size:
        return 0.0
    return round(math.floor((size / lot_size) + 1e-9) * lot_size, 8)


class QuotingEngine:
    """Computes dynamic bid/ask quotes without side effects or execution coupling."""

    def __init__(self, config: QuotingConfig) -> None:
        self._config = config

    def generate_quotes(
        self,
        snapshot: MarketSnapshot,
        book: MarketState,
        fair_value: FairValueEstimate | None,
        toxicity: ToxicitySignal,
        risk: RiskDecision,
        inventory: float | None = None,
        toxicity_response: ToxicityResponse | None = None,
    ) -> QuoteDecision:
        """Compute QuoteDecision from fair value, realized vol, toxicity, and risk caps.

        Formulas:
            reservation_price = fair_value - inventory_sensitivity * inventory
            spread = max(min_spread, tick_size,
                         base_spread + volatility_factor * volatility + toxicity_factor * toxicity_score)
            bid_price = reservation_price - (spread / 2) * bid_skew_mult
            ask_price = reservation_price + (spread / 2) * ask_skew_mult
        """
        cfg = self._config
        if (
            risk.halt_trading
            or fair_value is None
            or not book.is_valid
            or book.is_crossed
            or book.is_one_sided
            or (book.bid_volume <= 0.0 and book.ask_volume <= 0.0)
            or snapshot.tick_size < cfg.min_tick_size
        ):
            reason = (
                risk.halt_reason
                or book.invalid_reason
                or ("zero_book_liquidity" if (book.bid_volume <= 0.0 and book.ask_volume <= 0.0) else "invalid_market_or_risk_state")
            )
            return self._empty_quote(snapshot, reason)

        fv = fair_value.fair_value
        vol = fair_value.volatility
        tox_score = max(0.0, min(1.0, toxicity.score))
        inv = (
            inventory
            if inventory is not None
            else (
                risk.inventory
                if risk.inventory is not None
                else risk.inventory_ratio * cfg.reference_max_inventory
            )
        )

        if not (math.isfinite(fv) and fv > 0.0 and math.isfinite(vol) and vol >= 0.0 and math.isfinite(inv)):
            return self._empty_quote(snapshot, "non_finite_strategy_input")

        tick = snapshot.tick_size
        lot = snapshot.lot_size

        # 1. Inventory-aware reservation price.
        reservation_price = fv - cfg.inventory_sensitivity * inv

        # 2. Dynamic spread from base spread, volatility, and toxicity.
        raw_spread = cfg.base_spread + cfg.volatility_factor * vol + cfg.toxicity_factor * tox_score
        min_required_spread = max(cfg.min_spread, tick)
        spread = max(min_required_spread, raw_spread)
        if toxicity_response is not None:
            spread *= max(1.0, toxicity_response.spread_multiplier)
        half_spread = 0.5 * spread

        # 3. Toxicity-aware directional side adjustment & risky-side gating.
        allow_bid = risk.allow_bid
        allow_ask = risk.allow_ask
        response_size_scale = 1.0
        reason_parts = [f"regime={toxicity.regime.value}"]
        if toxicity_response is not None:
            allow_bid = allow_bid and toxicity_response.allow_bid
            allow_ask = allow_ask and toxicity_response.allow_ask
            response_size_scale = max(0.0, min(1.0, toxicity_response.size_multiplier))
            reason_parts.append(toxicity_response.reason)

        if tox_score >= cfg.toxicity_disable_threshold:
            if toxicity.directional_bias >= cfg.toxicity_directional_threshold:
                allow_ask = False
                reason_parts.append("ask_disabled_toxic_buy_flow")
            elif toxicity.directional_bias <= -cfg.toxicity_directional_threshold:
                allow_bid = False
                reason_parts.append("bid_disabled_toxic_sell_flow")
            else:
                allow_bid = False
                allow_ask = False
                reason_parts.append("both_sides_disabled_high_toxicity")

        skew_factor = cfg.directional_skew_mult * tox_score
        bid_mult = 1.0 + skew_factor * max(0.0, -toxicity.directional_bias)
        ask_mult = 1.0 + skew_factor * max(0.0, toxicity.directional_bias)

        raw_bid = reservation_price - half_spread * bid_mult
        raw_ask = reservation_price + half_spread * ask_mult

        bid_price = _floor_to_tick(raw_bid, tick) if allow_bid else None
        ask_price = _ceil_to_tick(raw_ask, tick) if allow_ask else None

        # Enforce price boundaries without clamping quotes across fair value.
        if bid_price is not None and (bid_price < cfg.min_price or bid_price > cfg.max_price):
            logger.warning("Bid price %.4f outside bounds [%.4f, %.4f]; suppressing bid", bid_price, cfg.min_price, cfg.max_price)
            bid_price = None
        if ask_price is not None and (ask_price < cfg.min_price or ask_price > cfg.max_price):
            logger.warning("Ask price %.4f outside bounds [%.4f, %.4f]; suppressing ask", ask_price, cfg.min_price, cfg.max_price)
            ask_price = None

        # Prevent crossed quotes and guarantee minimum spread after tick rounding.
        if bid_price is not None and ask_price is not None:
            while (ask_price - bid_price) + 1e-9 < min_required_spread or bid_price >= ask_price:
                if ask_price + tick <= cfg.max_price:
                    ask_price = round(ask_price + tick, 8)
                if (ask_price - bid_price) + 1e-9 < min_required_spread and bid_price - tick >= cfg.min_price:
                    bid_price = round(bid_price - tick, 8)
                if (ask_price + tick > cfg.max_price) and (bid_price - tick < cfg.min_price):
                    break
            if bid_price >= ask_price or (ask_price - bid_price) + 1e-9 < min_required_spread:
                return self._empty_quote(snapshot, "unable_to_satisfy_spread_within_price_bounds")

        # 4. Configurable bid/ask quantities scaled by toxicity and inventory skew.
        tox_size_scale = max(cfg.min_toxicity_size_scale, 1.0 - cfg.toxicity_size_reduction * tox_score)
        target_bid_size = cfg.base_bid_size * tox_size_scale * response_size_scale
        target_ask_size = cfg.base_ask_size * tox_size_scale * response_size_scale

        # Discourage adding risk on the overloaded inventory side.
        inv_ratio = risk.inventory_ratio
        if inv_ratio > cfg.soft_inventory_ratio:
            inv_taper = max(0.25, 1.0 - (inv_ratio - cfg.soft_inventory_ratio) / max(1e-6, 1.0 - cfg.soft_inventory_ratio))
            target_bid_size *= inv_taper
        elif inv_ratio < -cfg.soft_inventory_ratio:
            inv_taper = max(0.25, 1.0 - (abs(inv_ratio) - cfg.soft_inventory_ratio) / max(1e-6, 1.0 - cfg.soft_inventory_ratio))
            target_ask_size *= inv_taper

        bid_size = (
            _round_lot(min(target_bid_size, risk.max_bid_size), lot)
            if bid_price is not None
            else 0.0
        )
        ask_size = (
            _round_lot(min(target_ask_size, risk.max_ask_size), lot)
            if ask_price is not None
            else 0.0
        )

        if bid_size < cfg.min_order_size:
            bid_price = None
            bid_size = 0.0
        if ask_size < cfg.min_order_size:
            ask_price = None
            ask_size = 0.0

        return QuoteDecision(
            timestamp=snapshot.timestamp,
            symbol=snapshot.symbol,
            bid_price=bid_price,
            bid_size=bid_size,
            ask_price=ask_price,
            ask_size=ask_size,
            reservation_price=reservation_price,
            half_spread=half_spread,
            reason="|".join(reason_parts),
        )

    def _empty_quote(self, snapshot: MarketSnapshot, reason: str) -> QuoteDecision:
        return QuoteDecision(
            timestamp=snapshot.timestamp,
            symbol=snapshot.symbol,
            bid_price=None,
            bid_size=0.0,
            ask_price=None,
            ask_size=0.0,
            reservation_price=None,
            half_spread=0.0,
            reason=reason,
        )
