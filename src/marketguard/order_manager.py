"""Stateful order lifecycle management, duplicate-key guards, and portfolio accounting."""

from __future__ import annotations

import logging
import uuid
from typing import Protocol

from marketguard.config import QuotingConfig, RiskConfig
from marketguard.models import Fill, Order, OrderStatus, PortfolioState, QuoteDecision, Side

logger = logging.getLogger("marketguard.order_manager")


class OrderExecutionError(ValueError):
    """Raised when an invalid order operation (duplicate key, double fill, bad size) occurs."""


class ExecutionVenue(Protocol):
    """Adapter boundary separating MarketGuard execution from exchange protocols.

    A future Yubi tournament client implements this interface without modifying
    any quantitative strategy module.
    """

    def place_order(
        self,
        symbol: str,
        side: Side,
        price: float,
        size: float,
        timestamp: float,
        quote_key: str | None = None,
    ) -> Order:
        """Submit a new resting limit order."""

    def modify_order(
        self,
        order_id: str,
        new_price: float,
        new_size: float,
        timestamp: float,
    ) -> Order:
        """Modify price and/or size of an existing active order."""

    def cancel_order(self, order_id: str, timestamp: float) -> Order | None:
        """Cancel an active order by ID."""

    def get_active_orders(self) -> list[Order]:
        """Return currently working orders."""


class SimulatedOrderManager:
    """Local stateful order manager and exact cash/inventory accounting engine."""

    def __init__(self, quoting_config: QuotingConfig, risk_config: RiskConfig) -> None:
        self._quoting_config = quoting_config
        self._risk_config = risk_config
        self.portfolio = PortfolioState(
            cash=risk_config.initial_cash,
            peak_equity=risk_config.initial_cash,
        )
        self.active_bid: Order | None = None
        self.active_ask: Order | None = None
        self.order_history: list[Order] = []
        self._orders_by_id: dict[str, Order] = {}
        self._active_by_key: dict[str, Order] = {}
        self._key_by_order_id: dict[str, str] = {}
        self._seq = 0

        self.orders_placed: int = 0
        self.orders_modified: int = 0
        self.orders_cancelled: int = 0

    def reset(self) -> None:
        """Reset order, counter, and portfolio state for a fresh run."""
        self.portfolio = PortfolioState(
            cash=self._risk_config.initial_cash,
            peak_equity=self._risk_config.initial_cash,
        )
        self.active_bid = None
        self.active_ask = None
        self.order_history.clear()
        self._orders_by_id.clear()
        self._active_by_key.clear()
        self._key_by_order_id.clear()
        self._seq = 0
        self.orders_placed = 0
        self.orders_modified = 0
        self.orders_cancelled = 0

    def _next_id(self, prefix: str) -> str:
        self._seq += 1
        return f"{prefix}-{self._seq:06d}-{uuid.uuid4().hex[:6]}"

    @staticmethod
    def default_quote_key(symbol: str, side: Side) -> str:
        """Canonical quote key per symbol and side."""
        return f"{symbol}:{side.value}"

    def place_order(
        self,
        symbol: str,
        side: Side,
        price: float,
        size: float,
        timestamp: float,
        quote_key: str | None = None,
    ) -> Order:
        """Create and activate a new resting limit order, preventing duplicate active keys."""
        if price <= 0.0 or size <= 0.0:
            raise OrderExecutionError(f"Invalid order parameters: price={price}, size={size}")

        key = quote_key or self.default_quote_key(symbol, side)
        existing = self._active_by_key.get(key)
        if existing is not None and existing.is_active:
            raise OrderExecutionError(
                f"Duplicate active order prevented for quote_key='{key}' (active_id={existing.order_id})"
            )

        order = Order(
            order_id=self._next_id("ord"),
            symbol=symbol,
            side=side,
            price=price,
            size=size,
            status=OrderStatus.OPEN,
            created_at=timestamp,
            updated_at=timestamp,
        )
        self._orders_by_id[order.order_id] = order
        self._active_by_key[key] = order
        self._key_by_order_id[order.order_id] = key
        self.order_history.append(order)
        self.orders_placed += 1

        if side is Side.BUY:
            self.active_bid = order
        else:
            self.active_ask = order
        return order

    def modify_order(
        self,
        order_id: str,
        new_price: float,
        new_size: float,
        timestamp: float,
    ) -> Order:
        """Modify an active order's price and total quantity safely."""
        order = self._orders_by_id.get(order_id)
        if order is None:
            raise KeyError(f"Unknown order_id: {order_id}")
        if not order.is_active:
            raise OrderExecutionError(
                f"Cannot modify inactive order {order_id} with status {order.status}"
            )
        if new_price <= 0.0 or new_size <= 0.0:
            raise OrderExecutionError(
                f"Invalid modification parameters: new_price={new_price}, new_size={new_size}"
            )
        if new_size < order.filled_size - 1e-9:
            raise OrderExecutionError(
                f"Cannot reduce order {order_id} size ({new_size}) below filled_size ({order.filled_size})"
            )

        order.price = new_price
        order.size = max(order.filled_size, new_size)
        order.updated_at = timestamp
        self.orders_modified += 1
        if order.remaining_size <= 1e-9:
            self._deactivate_order(order, OrderStatus.FILLED, timestamp)
        return order

    def cancel_order(self, order_id: str, timestamp: float) -> Order | None:
        """Cancel a resting order if still active."""
        order = self._orders_by_id.get(order_id)
        if order is None or not order.is_active:
            return None
        self._deactivate_order(order, OrderStatus.CANCELLED, timestamp)
        self.orders_cancelled += 1
        return order

    def _deactivate_order(self, order: Order, status: OrderStatus, timestamp: float) -> None:
        order.status = status
        order.updated_at = timestamp
        key = self._key_by_order_id.get(order.order_id)
        if key is not None and self._active_by_key.get(key) is order:
            self._active_by_key.pop(key, None)
        if self.active_bid is order:
            self.active_bid = None
        if self.active_ask is order:
            self.active_ask = None

    def get_active_orders(self) -> list[Order]:
        """Return currently active working orders."""
        return [order for order in self._active_by_key.values() if order.is_active]

    def cancel_all(self, timestamp: float) -> list[Order]:
        """Cancel all working orders immediately."""
        cancelled: list[Order] = []
        for order in list(self.get_active_orders()):
            res = self.cancel_order(order.order_id, timestamp)
            if res is not None:
                cancelled.append(res)
        return cancelled

    def sync_quotes(self, quote: QuoteDecision, tick_size: float) -> None:
        """Reconcile active resting orders with the latest QuoteDecision."""
        tol = self._quoting_config.quote_replace_tolerance_ticks * tick_size

        self._sync_side(
            side=Side.BUY,
            current=self.active_bid,
            target_price=quote.bid_price,
            target_size=quote.bid_size,
            symbol=quote.symbol,
            timestamp=quote.timestamp,
            price_tol=tol,
        )
        self._sync_side(
            side=Side.SELL,
            current=self.active_ask,
            target_price=quote.ask_price,
            target_size=quote.ask_size,
            symbol=quote.symbol,
            timestamp=quote.timestamp,
            price_tol=tol,
        )

    def _sync_side(
        self,
        side: Side,
        current: Order | None,
        target_price: float | None,
        target_size: float,
        symbol: str,
        timestamp: float,
        price_tol: float,
    ) -> None:
        if target_price is None or target_size <= 0.0:
            if current is not None and current.is_active:
                self.cancel_order(current.order_id, timestamp)
            return

        if current is not None and current.is_active:
            price_diff = abs(current.price - target_price)
            size_diff = abs(current.remaining_size - target_size)
            if price_diff <= price_tol and size_diff < 1e-9:
                return
            self.cancel_order(current.order_id, timestamp)

        self.place_order(
            symbol=symbol,
            side=side,
            price=target_price,
            size=target_size,
            timestamp=timestamp,
        )

    def apply_fill(
        self,
        order_id: str,
        fill_price: float,
        fill_size: float,
        timestamp: float,
        mid_at_fill: float,
        fee_bps: float,
    ) -> Fill:
        """Apply an execution fill, guaranteeing an order cannot be filled twice."""
        order = self._orders_by_id.get(order_id)
        if order is None:
            raise KeyError(f"Unknown order_id: {order_id}")
        if not order.is_active or order.remaining_size <= 1e-9:
            raise OrderExecutionError(
                f"Cannot fill inactive or already-filled order {order_id} (status={order.status.value})"
            )
        if fill_size <= 0.0 or fill_size > order.remaining_size + 1e-9:
            raise OrderExecutionError(
                f"Invalid fill_size={fill_size} for order {order_id} "
                f"(remaining={order.remaining_size})"
            )

        actual_size = min(fill_size, order.remaining_size)
        notional = actual_size * fill_price
        fee = notional * (fee_bps / 10000.0)

        order.filled_size += actual_size
        order.updated_at = timestamp
        if order.remaining_size <= 1e-9:
            self._deactivate_order(order, OrderStatus.FILLED, timestamp)
        else:
            order.status = OrderStatus.PARTIALLY_FILLED

        self._update_portfolio(order.side, actual_size, fill_price, fee)

        fill = Fill(
            fill_id=self._next_id("fil"),
            order_id=order.order_id,
            symbol=order.symbol,
            side=order.side,
            price=fill_price,
            size=actual_size,
            timestamp=timestamp,
            fee=fee,
            mid_at_fill=mid_at_fill,
        )
        self.portfolio.fills.append(fill)
        return fill

    def _update_portfolio(self, side: Side, size: float, price: float, fee: float) -> None:
        """Update cash, inventory, average entry price, and realized P&L exactly."""
        p = self.portfolio
        signed_qty = side.sign * size

        # Buy fill: cash decreases by execution price * qty (+ transaction fee).
        # Sell fill: cash increases by execution price * qty (- transaction fee).
        p.cash += -signed_qty * price - fee
        p.fees_paid += fee
        p.realized_pnl -= fee

        old_inv = p.inventory
        new_inv = old_inv + signed_qty

        if abs(old_inv) < 1e-12:
            p.avg_entry_price = price
        elif old_inv * signed_qty > 0.0:
            p.avg_entry_price = (
                abs(old_inv) * p.avg_entry_price + size * price
            ) / abs(new_inv)
        else:
            closed_qty = min(abs(old_inv), size)
            old_sign = 1.0 if old_inv > 0.0 else -1.0
            p.realized_pnl += closed_qty * (price - p.avg_entry_price) * old_sign
            if abs(new_inv) < 1e-12:
                p.avg_entry_price = 0.0
                new_inv = 0.0
            elif new_inv * old_inv < 0.0:
                p.avg_entry_price = price

        p.inventory = new_inv
