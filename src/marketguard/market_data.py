"""Market data parsing, validation, staleness detection, and order-book metrics."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from typing import Any

from marketguard.config import MarketDataConfig
from marketguard.models import (
    MarketSnapshot,
    MarketState,
    OrderBook,
    OrderBookLevel,
    Side,
    TradeEvent,
)

logger = logging.getLogger("marketguard.market_data")


class MarketDataError(ValueError):
    """Raised when market snapshot data is malformed or violates hard schema constraints."""


def _require_present(mapping: dict[str, Any], key: str, context: str) -> Any:
    if key not in mapping or mapping[key] is None:
        raise MarketDataError(f"Missing required field '{key}' in {context}")
    return mapping[key]


def _parse_level(raw_level: Any, side_name: str) -> OrderBookLevel:
    if not isinstance(raw_level, dict):
        raise MarketDataError(f"{side_name} level must be a dict, got {type(raw_level).__name__}")
    price_val = float(_require_present(raw_level, "price", f"{side_name} level"))
    size_val = float(_require_present(raw_level, "size", f"{side_name} level"))
    return OrderBookLevel(price=price_val, size=size_val)


def _parse_trade(raw_trade: Any, default_ts: float) -> TradeEvent:
    if not isinstance(raw_trade, dict):
        raise MarketDataError(f"Trade event must be a dict, got {type(raw_trade).__name__}")
    price_val = float(_require_present(raw_trade, "price", "trade event"))
    size_val = float(_require_present(raw_trade, "size", "trade event"))
    side_raw = str(_require_present(raw_trade, "side", "trade event")).lower()
    ts_raw = raw_trade.get("timestamp", default_ts)
    ts_val = float(default_ts if ts_raw is None else ts_raw)
    return TradeEvent(
        price=price_val,
        size=size_val,
        side=Side(side_raw),
        timestamp=ts_val,
    )


def parse_snapshot(raw: dict[str, Any]) -> MarketSnapshot:
    """Parse and validate a raw snapshot dictionary into a MarketSnapshot."""
    if not isinstance(raw, dict):
        raise MarketDataError(f"Snapshot must be a dict, got {type(raw).__name__}")

    try:
        timestamp = float(_require_present(raw, "timestamp", "snapshot"))
        symbol = str(_require_present(raw, "symbol", "snapshot"))
        raw_bids = _require_present(raw, "bids", "snapshot")
        raw_asks = _require_present(raw, "asks", "snapshot")
        if not isinstance(raw_bids, list) or not isinstance(raw_asks, list):
            raise MarketDataError("Snapshot 'bids' and 'asks' must be lists")

        tick_raw = raw.get("tick_size", 0.01)
        lot_raw = raw.get("lot_size", 1.0)
        if tick_raw is None or lot_raw is None:
            raise MarketDataError("Snapshot 'tick_size' and 'lot_size' cannot be null")

        bids = tuple(
            sorted(
                (_parse_level(lvl, "bid") for lvl in raw_bids),
                key=lambda level: level.price,
                reverse=True,
            )
        )
        asks = tuple(
            sorted(
                (_parse_level(lvl, "ask") for lvl in raw_asks),
                key=lambda level: level.price,
            )
        )

        raw_trades = raw.get("trades", [])
        if raw_trades is None:
            raise MarketDataError("Snapshot 'trades' cannot be null")
        trades = tuple(_parse_trade(tr, timestamp) for tr in raw_trades)

        return MarketSnapshot(
            timestamp=timestamp,
            symbol=symbol,
            bids=bids,
            asks=asks,
            trades=trades,
            tick_size=float(tick_raw),
            lot_size=float(lot_raw),
        )
    except MarketDataError:
        raise
    except (KeyError, TypeError, ValueError) as exc:
        raise MarketDataError(f"Invalid market snapshot payload: {exc}") from exc


def load_market_snapshots(path: str | Path) -> list[MarketSnapshot]:
    """Load and parse a JSON market feed file into ordered MarketSnapshot objects."""
    file_path = Path(path)
    if not file_path.exists():
        raise MarketDataError(f"Market data file not found: {file_path}")

    try:
        payload = json.loads(file_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise MarketDataError(f"Failed to parse JSON in {file_path}: {exc}") from exc

    raw_snapshots = payload.get("snapshots") if isinstance(payload, dict) else payload
    if not isinstance(raw_snapshots, list) or not raw_snapshots:
        raise MarketDataError(f"Expected non-empty snapshot list in {file_path}")

    snapshots = [parse_snapshot(item) for item in raw_snapshots]
    logger.info(
        "Loaded market feed",
        extra={"structured": {"path": str(file_path), "count": len(snapshots)}},
    )
    return snapshots


def summarize_trade_flow(trades: tuple[TradeEvent, ...]) -> tuple[float, float, float]:
    """Aggregate validated buy volume, sell volume, and net imbalance from trade events.

    Returns (buy_volume, sell_volume, trade_imbalance) with 0.0 imbalance when empty.
    """
    if not trades:
        return 0.0, 0.0, 0.0

    buy_vol = 0.0
    sell_vol = 0.0
    for trade in trades:
        if not math.isfinite(trade.size) or trade.size <= 0.0:
            continue
        if trade.side is Side.BUY:
            buy_vol += trade.size
        else:
            sell_vol += trade.size

    total = buy_vol + sell_vol
    if total <= 0.0:
        return 0.0, 0.0, 0.0
    imbalance = max(-1.0, min(1.0, (buy_vol - sell_vol) / total))
    return buy_vol, sell_vol, imbalance


class MarketDataProcessor:
    """Validates snapshots, detects staleness, and builds MarketState metrics."""

    def __init__(self, config: MarketDataConfig) -> None:
        self._config = config
        self._last_timestamp: float | None = None

    def reset(self) -> None:
        """Reset timestamp monotonicity tracking between independent runs."""
        self._last_timestamp = None

    def validate_for_strategy(self, state: MarketState) -> MarketState:
        """Explicit guard preventing invalid or stale MarketState from entering strategy."""
        if not state.is_valid:
            raise MarketDataError(
                f"Invalid MarketState blocked from strategy: {state.invalid_reason}"
            )
        return state

    def process(
        self,
        snapshot: MarketSnapshot,
        current_time: float | None = None,
    ) -> MarketState:
        """Validate snapshot and compute best quotes, mid, spread, and order-book imbalance."""
        self._validate_snapshot_fields(snapshot)
        book = snapshot.order_book

        is_stale = False
        stale_reason: str | None = None

        if current_time is not None:
            if not math.isfinite(current_time):
                raise MarketDataError(f"current_time must be finite, got {current_time}")
            age = current_time - snapshot.timestamp
            if age > self._config.max_staleness_seconds:
                is_stale = True
                stale_reason = (
                    f"stale_market_data: age={age:.3f}s > "
                    f"max={self._config.max_staleness_seconds:.3f}s"
                )
            elif age < 0.0:
                is_stale = True
                stale_reason = f"future_timestamp: snapshot={snapshot.timestamp:.3f} > now={current_time:.3f}"

        if self._last_timestamp is not None and snapshot.timestamp <= self._last_timestamp:
            is_stale = True
            stale_reason = (
                f"stale_or_out_of_order_timestamp: {snapshot.timestamp:.3f} <= {self._last_timestamp:.3f}"
            )
        else:
            self._last_timestamp = snapshot.timestamp

        bid_volume, ask_volume, imbalance = self._compute_imbalance(book)

        if book.is_empty:
            reason = stale_reason or "empty_order_book"
            logger.warning("Empty order book at ts=%.3f (%s)", snapshot.timestamp, reason)
            return MarketState(
                timestamp=snapshot.timestamp,
                symbol=snapshot.symbol,
                best_bid=None,
                best_ask=None,
                mid_price=None,
                spread=None,
                bid_volume=0.0,
                ask_volume=0.0,
                imbalance=0.0,
                microprice=None,
                is_empty=True,
                is_one_sided=True,
                is_crossed=False,
                is_stale=is_stale,
                is_valid=False,
                invalid_reason=reason,
            )

        if book.is_one_sided:
            reason = stale_reason or "one_sided_order_book"
            logger.warning("One-sided order book at ts=%.3f (%s)", snapshot.timestamp, reason)
            return MarketState(
                timestamp=snapshot.timestamp,
                symbol=snapshot.symbol,
                best_bid=book.best_bid,
                best_ask=book.best_ask,
                mid_price=None,
                spread=None,
                bid_volume=bid_volume,
                ask_volume=ask_volume,
                imbalance=imbalance,
                microprice=None,
                is_empty=False,
                is_one_sided=True,
                is_crossed=False,
                is_stale=is_stale,
                is_valid=False,
                invalid_reason=reason,
            )

        best_bid = book.best_bid
        best_ask = book.best_ask
        assert best_bid is not None and best_ask is not None

        if best_bid < self._config.min_valid_price or best_ask < self._config.min_valid_price:
            raise MarketDataError(
                f"Prices below minimum valid threshold ({self._config.min_valid_price}): "
                f"bid={best_bid}, ask={best_ask}"
            )

        spread = best_ask - best_bid
        mid_price = 0.5 * (best_bid + best_ask)
        is_crossed = spread <= 0.0

        top_bid_sz = book.bids[0].size
        top_ask_sz = book.asks[0].size
        top_denom = top_bid_sz + top_ask_sz
        if top_denom > 0.0:
            microprice = (best_bid * top_ask_sz + best_ask * top_bid_sz) / top_denom
        else:
            microprice = mid_price

        invalid_reason: str | None = None
        if is_crossed:
            invalid_reason = f"crossed_or_locked_book: bid={best_bid:.4f}, ask={best_ask:.4f}"
            logger.warning("Crossed or locked order book at ts=%.3f (%s)", snapshot.timestamp, invalid_reason)
        elif is_stale:
            invalid_reason = stale_reason
            logger.warning("Stale market data at ts=%.3f (%s)", snapshot.timestamp, invalid_reason)

        is_valid = (not is_crossed) and (not is_stale)

        return MarketState(
            timestamp=snapshot.timestamp,
            symbol=snapshot.symbol,
            best_bid=best_bid,
            best_ask=best_ask,
            mid_price=mid_price,
            spread=spread,
            bid_volume=bid_volume,
            ask_volume=ask_volume,
            imbalance=imbalance,
            microprice=microprice,
            is_empty=False,
            is_one_sided=False,
            is_crossed=is_crossed,
            is_stale=is_stale,
            is_valid=is_valid,
            invalid_reason=invalid_reason,
        )

    def extract_trade_flow(self, snapshot: MarketSnapshot) -> tuple[float, float, float]:
        """Extract validated buy volume, sell volume, and imbalance from a snapshot."""
        return summarize_trade_flow(snapshot.trades)

    def _validate_snapshot_fields(self, snapshot: MarketSnapshot) -> None:
        if snapshot is None:
            raise MarketDataError("Snapshot cannot be None")
        if not math.isfinite(snapshot.timestamp):
            raise MarketDataError(f"Invalid snapshot timestamp: {snapshot.timestamp}")
        if not snapshot.symbol or not snapshot.symbol.strip():
            raise MarketDataError("Snapshot symbol cannot be empty")
        for level in snapshot.bids:
            if not math.isfinite(level.price) or level.price <= 0.0:
                raise MarketDataError(f"Invalid bid price: {level.price}")
            if not math.isfinite(level.size) or level.size < 0.0:
                raise MarketDataError(f"Invalid negative/non-finite bid size: {level.size}")
        for level in snapshot.asks:
            if not math.isfinite(level.price) or level.price <= 0.0:
                raise MarketDataError(f"Invalid ask price: {level.price}")
            if not math.isfinite(level.size) or level.size < 0.0:
                raise MarketDataError(f"Invalid negative/non-finite ask size: {level.size}")

    def _compute_imbalance(self, book: OrderBook) -> tuple[float, float, float]:
        """Compute bid volume, ask volume, and imbalance in [-1, 1] safely."""
        weighted_bid = 0.0
        weighted_ask = 0.0
        for idx in range(self._config.obi_levels):
            weight = 1.0 if self._config.obi_decay == 0.0 else math.exp(-self._config.obi_decay * idx)
            if idx < len(book.bids):
                weighted_bid += weight * book.bids[idx].size
            if idx < len(book.asks):
                weighted_ask += weight * book.asks[idx].size

        total = weighted_bid + weighted_ask
        if total <= 0.0:
            return weighted_bid, weighted_ask, 0.0

        imbalance = (weighted_bid - weighted_ask) / total
        imbalance = max(-1.0, min(1.0, imbalance))
        return weighted_bid, weighted_ask, imbalance
