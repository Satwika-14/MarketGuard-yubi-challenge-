"""MarketGuard: Automated adversarial market-making agent foundation."""

from marketguard.config import MarketGuardConfig, configure_logging
from marketguard.models import (
    AskLevel,
    BidLevel,
    BookMetrics,
    FairValueEstimate,
    Fill,
    MarketSnapshot,
    MarketState,
    Order,
    OrderBook,
    OrderBookLevel,
    OrderStatus,
    PortfolioState,
    QuoteDecision,
    RiskDecision,
    Side,
    TickTrace,
    ToxicityRegime,
    ToxicitySignal,
    TradeEvent,
    TradePrint,
)

__all__ = [
    "AskLevel",
    "BidLevel",
    "BookMetrics",
    "FairValueEstimate",
    "Fill",
    "MarketGuardConfig",
    "MarketSnapshot",
    "MarketState",
    "Order",
    "OrderBook",
    "OrderBookLevel",
    "OrderStatus",
    "PortfolioState",
    "QuoteDecision",
    "RiskDecision",
    "Side",
    "TickTrace",
    "ToxicityRegime",
    "ToxicitySignal",
    "TradeEvent",
    "TradePrint",
    "configure_logging",
]

__version__ = "0.1.0"
