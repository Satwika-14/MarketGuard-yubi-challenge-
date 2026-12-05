"""Core typed domain models for MarketGuard."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import Enum


class Side(str, Enum):
    """Order or trade side."""

    BUY = "buy"
    SELL = "sell"

    @property
    def sign(self) -> int:
        """Signed direction: +1 for BUY, -1 for SELL."""
        return 1 if self is Side.BUY else -1


class OrderStatus(str, Enum):
    """Lifecycle status of an order."""

    NEW = "new"
    OPEN = "open"
    PARTIALLY_FILLED = "partially_filled"
    FILLED = "filled"
    CANCELLED = "cancelled"
    REJECTED = "rejected"


class ToxicityRegime(str, Enum):
    """Discrete toxicity regime derived from the continuous toxicity score."""

    NORMAL = "normal"
    ELEVATED = "elevated"
    TOXIC = "toxic"


def _validate_finite_positive(value: float, name: str) -> None:
    if not math.isfinite(value) or value <= 0.0:
        raise ValueError(f"{name} must be finite and > 0, got {value}")


def _validate_finite_non_negative(value: float, name: str) -> None:
    if not math.isfinite(value) or value < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value}")


def _validate_finite(value: float, name: str) -> None:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value}")


@dataclass(frozen=True)
class OrderBookLevel:
    """Single aggregated bid or ask level on an L2 order book."""

    price: float
    size: float

    def __post_init__(self) -> None:
        _validate_finite_positive(self.price, "OrderBookLevel.price")
        _validate_finite_non_negative(self.size, "OrderBookLevel.size")


BidLevel = OrderBookLevel
AskLevel = OrderBookLevel


@dataclass(frozen=True)
class TradeEvent:
    """Executed public market trade event observed in a snapshot."""

    price: float
    size: float
    side: Side
    timestamp: float

    def __post_init__(self) -> None:
        _validate_finite_positive(self.price, "TradeEvent.price")
        _validate_finite_positive(self.size, "TradeEvent.size")
        _validate_finite(self.timestamp, "TradeEvent.timestamp")


TradePrint = TradeEvent


@dataclass(frozen=True)
class OrderBook:
    """Validated L2 order book with sorted bid (descending) and ask (ascending) levels."""

    symbol: str
    bids: tuple[OrderBookLevel, ...]
    asks: tuple[OrderBookLevel, ...]
    tick_size: float = 0.01
    lot_size: float = 1.0

    def __post_init__(self) -> None:
        if not self.symbol.strip():
            raise ValueError("OrderBook.symbol must be non-empty")
        _validate_finite_positive(self.tick_size, "OrderBook.tick_size")
        _validate_finite_positive(self.lot_size, "OrderBook.lot_size")

    @property
    def best_bid(self) -> float | None:
        """Highest bid price if bid side is non-empty."""
        return self.bids[0].price if self.bids else None

    @property
    def best_ask(self) -> float | None:
        """Lowest ask price if ask side is non-empty."""
        return self.asks[0].price if self.asks else None

    @property
    def is_empty(self) -> bool:
        """Whether both bid and ask sides are empty."""
        return len(self.bids) == 0 and len(self.asks) == 0

    @property
    def is_one_sided(self) -> bool:
        """Whether at least one side of the order book is empty."""
        return len(self.bids) == 0 or len(self.asks) == 0

    @property
    def is_crossed(self) -> bool:
        """Whether best bid is at or above best ask."""
        if self.best_bid is None or self.best_ask is None:
            return False
        return self.best_bid >= self.best_ask


@dataclass(frozen=True)
class MarketSnapshot:
    """Normalized L2 order-book snapshot plus trade events for one symbol."""

    timestamp: float
    symbol: str
    bids: tuple[OrderBookLevel, ...]
    asks: tuple[OrderBookLevel, ...]
    trades: tuple[TradeEvent, ...] = ()
    tick_size: float = 0.01
    lot_size: float = 1.0

    def __post_init__(self) -> None:
        _validate_finite(self.timestamp, "MarketSnapshot.timestamp")
        if not self.symbol.strip():
            raise ValueError("MarketSnapshot.symbol must be non-empty")
        _validate_finite_positive(self.tick_size, "MarketSnapshot.tick_size")
        _validate_finite_positive(self.lot_size, "MarketSnapshot.lot_size")

    @property
    def order_book(self) -> OrderBook:
        """Construct an OrderBook view of this snapshot's levels."""
        return OrderBook(
            symbol=self.symbol,
            bids=self.bids,
            asks=self.asks,
            tick_size=self.tick_size,
            lot_size=self.lot_size,
        )


@dataclass(frozen=True)
class MarketState:
    """Validated market state and derived microstructure metrics for one snapshot."""

    timestamp: float
    symbol: str
    best_bid: float | None
    best_ask: float | None
    mid_price: float | None
    spread: float | None
    bid_volume: float
    ask_volume: float
    imbalance: float
    microprice: float | None
    is_empty: bool
    is_one_sided: bool
    is_crossed: bool
    is_stale: bool
    is_valid: bool
    invalid_reason: str | None = None

    @property
    def obi(self) -> float:
        """Alias for order-book imbalance."""
        return self.imbalance

    @property
    def total_bid_depth(self) -> float:
        """Alias for total evaluated bid volume."""
        return self.bid_volume

    @property
    def total_ask_depth(self) -> float:
        """Alias for total evaluated ask volume."""
        return self.ask_volume


BookMetrics = MarketState


@dataclass(frozen=True)
class FairValueEstimate:
    """Estimated fair value and EWMA return volatility at a snapshot."""

    timestamp: float
    fair_value: float
    mid_price: float
    microprice: float
    volatility: float
    obi_adjustment: float


@dataclass(frozen=True)
class ToxicitySignal:
    """Adverse-selection and toxic order-flow diagnostics."""

    timestamp: float
    score: float
    regime: ToxicityRegime
    trade_imbalance: float
    adverse_markout_rate: float
    jump_shock: float
    directional_bias: float


@dataclass(frozen=True)
class RiskDecision:
    """Pre-quote risk authorization produced by RiskManager."""

    allow_bid: bool
    allow_ask: bool
    max_bid_size: float
    max_ask_size: float
    halt_trading: bool
    halt_reason: str | None
    inventory_ratio: float
    inventory: float | None = None


@dataclass(frozen=True)
class QuoteDecision:
    """Pure strategy output specifying desired two-sided quotes."""

    timestamp: float
    symbol: str
    bid_price: float | None
    bid_size: float
    ask_price: float | None
    ask_size: float
    reservation_price: float | None
    half_spread: float
    reason: str = "normal"

    def __post_init__(self) -> None:
        if self.bid_price is not None and self.ask_price is not None:
            if self.bid_price >= self.ask_price:
                raise ValueError(
                    f"Self-crossed QuoteDecision: bid_price={self.bid_price} >= ask_price={self.ask_price}"
                )


@dataclass
class Order:
    """Mutable resting order tracked by OrderManager."""

    order_id: str
    symbol: str
    side: Side
    price: float
    size: float
    filled_size: float = 0.0
    status: OrderStatus = OrderStatus.NEW
    created_at: float = 0.0
    updated_at: float = 0.0

    @property
    def remaining_size(self) -> float:
        """Unfilled quantity remaining on the book."""
        return max(0.0, self.size - self.filled_size)

    @property
    def is_active(self) -> bool:
        """Whether order is still working on the book."""
        return self.status in {
            OrderStatus.NEW,
            OrderStatus.OPEN,
            OrderStatus.PARTIALLY_FILLED,
        }


@dataclass(frozen=True)
class Fill:
    """Execution fill record for an order."""

    fill_id: str
    order_id: str
    symbol: str
    side: Side
    price: float
    size: float
    timestamp: float
    fee: float = 0.0
    mid_at_fill: float = 0.0


@dataclass
class PortfolioState:
    """Real-time cash, inventory, and P&L tracking state."""

    cash: float
    inventory: float = 0.0
    realized_pnl: float = 0.0
    fees_paid: float = 0.0
    avg_entry_price: float = 0.0
    peak_equity: float = 0.0
    halted: bool = False
    fills: list[Fill] = field(default_factory=list)

    def mark_to_market_equity(self, reference_price: float) -> float:
        """Total equity = cash + inventory * reference_price."""
        return self.cash + self.inventory * reference_price

    def unrealized_pnl(self, reference_price: float) -> float:
        """Unrealized mark-to-market P&L on open inventory."""
        if abs(self.inventory) < 1e-12:
            return 0.0
        return self.inventory * (reference_price - self.avg_entry_price)


@dataclass(frozen=True)
class TickTrace:
    """Per-tick telemetry record used for reporting and Streamlit charts."""

    timestamp: float
    mid_price: float
    fair_value: float
    bid_price: float | None
    ask_price: float | None
    bid_size: float
    ask_size: float
    inventory: float
    equity: float
    pnl: float
    drawdown: float
    toxicity_score: float
    toxicity_regime: str
    volatility: float
    obi: float
    halted: bool
    fills_this_tick: int
