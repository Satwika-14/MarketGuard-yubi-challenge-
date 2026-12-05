"""Centralized configuration and structured logging for MarketGuard."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass, field
from typing import Any


class JsonLogFormatter(logging.Formatter):
    """Structured JSON log formatter for machine-parseable diagnostics."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, self.datefmt),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        extra_data = getattr(record, "structured", None)
        if isinstance(extra_data, dict):
            payload["context"] = extra_data
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", json_format: bool = False) -> None:
    """Configure root logger for MarketGuard with structured formatting."""
    root = logging.getLogger("marketguard")
    root.setLevel(getattr(logging, level.upper(), logging.INFO))
    root.handlers.clear()
    handler = logging.StreamHandler()
    if json_format:
        handler.setFormatter(JsonLogFormatter())
    else:
        handler.setFormatter(
            logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s")
        )
    root.addHandler(handler)
    root.propagate = False


@dataclass(frozen=True)
class MarketDataConfig:
    """Parameters governing order-book validation, staleness, and imbalance calculation."""

    obi_levels: int = 3
    obi_decay: float = 0.0
    min_valid_price: float = 1e-6
    max_staleness_seconds: float = 5.0

    def __post_init__(self) -> None:
        if self.obi_levels < 1:
            raise ValueError("obi_levels must be >= 1")
        if self.obi_decay < 0.0:
            raise ValueError("obi_decay must be >= 0.0")
        if self.min_valid_price <= 0.0:
            raise ValueError("min_valid_price must be > 0.0")
        if self.max_staleness_seconds <= 0.0:
            raise ValueError("max_staleness_seconds must be > 0.0")


@dataclass(frozen=True)
class FairValueConfig:
    """Parameters for fair value imbalance sensitivity and EWMA volatility."""

    sensitivity: float = 0.05
    ewma_alpha: float = 0.15
    initial_vol: float = 0.0003
    min_vol: float = 0.00005
    max_vol: float = 0.05

    def __post_init__(self) -> None:
        if self.sensitivity < 0.0:
            raise ValueError("sensitivity must be >= 0.0")
        if not 0.0 < self.ewma_alpha <= 1.0:
            raise ValueError("ewma_alpha must be in (0, 1]")
        if not (0.0 < self.min_vol <= self.initial_vol <= self.max_vol):
            raise ValueError("volatility bounds must satisfy 0 < min_vol <= initial_vol <= max_vol")


@dataclass(frozen=True)
class ToxicityConfig:
    """Parameters for rolling volatility, toxic flow detection, and response policy."""

    trade_window: int = 20
    price_window: int = 5
    volatility_window: int = 20
    markout_horizon: int = 3
    markout_window: int = 25
    weight_trade_imbalance: float = 0.50
    weight_adverse_markout: float = 0.20
    weight_jump_shock: float = 0.30
    elevated_threshold: float = 0.35
    toxic_threshold: float = 0.65
    jump_z_scale: float = 3.0
    min_vol_floor: float = 0.0005
    directional_halt_bias: float = 0.50
    moderate_spread_multiplier: float = 1.75
    high_spread_multiplier: float = 3.0
    moderate_size_multiplier: float = 0.55
    high_size_multiplier: float = 0.20

    def __post_init__(self) -> None:
        if (
            self.trade_window < 1
            or self.price_window < 2
            or self.volatility_window < 2
            or self.markout_horizon < 1
            or self.markout_window < 1
        ):
            raise ValueError("toxicity windows and horizons must be >= minimum valid sizes")
        total_w = (
            self.weight_trade_imbalance
            + self.weight_adverse_markout
            + self.weight_jump_shock
        )
        if abs(total_w - 1.0) > 1e-6:
            raise ValueError(f"toxicity weights must sum to 1.0, got {total_w:.6f}")
        if not (0.0 <= self.elevated_threshold < self.toxic_threshold <= 1.0):
            raise ValueError("thresholds must satisfy 0 <= elevated < toxic <= 1")
        if self.jump_z_scale <= 0.0 or self.min_vol_floor <= 0.0:
            raise ValueError("jump_z_scale and min_vol_floor must be > 0")
        if not 0.0 <= self.directional_halt_bias <= 1.0:
            raise ValueError("directional_halt_bias must be in [0, 1]")
        if self.moderate_spread_multiplier < 1.0 or self.high_spread_multiplier < self.moderate_spread_multiplier:
            raise ValueError("spread multipliers must satisfy 1.0 <= moderate <= high")
        if not (0.0 <= self.high_size_multiplier <= self.moderate_size_multiplier <= 1.0):
            raise ValueError("size multipliers must satisfy 0 <= high <= moderate <= 1")


@dataclass(frozen=True)
class QuotingConfig:
    """Parameters for inventory-aware reservation pricing and dynamic spread quoting."""

    inventory_sensitivity: float = 0.005
    base_spread: float = 0.02
    min_spread: float = 0.02
    volatility_factor: float = 25.0
    toxicity_factor: float = 0.12
    directional_skew_mult: float = 0.75
    toxicity_disable_threshold: float = 0.70
    toxicity_directional_threshold: float = 0.45
    toxicity_size_reduction: float = 0.65
    min_toxicity_size_scale: float = 0.25
    base_bid_size: float = 5.0
    base_ask_size: float = 5.0
    min_order_size: float = 1.0
    min_tick_size: float = 0.0001
    min_price: float = 0.01
    max_price: float = 1_000_000.0
    soft_inventory_ratio: float = 0.60
    quote_replace_tolerance_ticks: float = 0.5
    reference_max_inventory: float = 30.0
    # Optional compatibility aliases used by interactive dashboard sliders.
    risk_aversion_gamma: float | None = None
    toxicity_spread_mult: float | None = None

    def __post_init__(self) -> None:
        if self.inventory_sensitivity < 0.0:
            raise ValueError("inventory_sensitivity must be >= 0")
        if self.base_spread < 0.0 or self.min_spread <= 0.0:
            raise ValueError("base_spread must be >= 0 and min_spread > 0")
        if self.volatility_factor < 0.0 or self.toxicity_factor < 0.0:
            raise ValueError("volatility_factor and toxicity_factor must be >= 0")
        if self.directional_skew_mult < 0.0:
            raise ValueError("directional_skew_mult must be >= 0")
        if not (0.0 <= self.toxicity_disable_threshold <= 1.0):
            raise ValueError("toxicity_disable_threshold must be in [0, 1]")
        if not (0.0 <= self.toxicity_directional_threshold <= 1.0):
            raise ValueError("toxicity_directional_threshold must be in [0, 1]")
        if not (0.0 <= self.toxicity_size_reduction <= 1.0):
            raise ValueError("toxicity_size_reduction must be in [0, 1]")
        if not (0.0 < self.min_toxicity_size_scale <= 1.0):
            raise ValueError("min_toxicity_size_scale must be in (0, 1]")
        if self.min_order_size <= 0.0:
            raise ValueError("min_order_size must be > 0")
        if self.base_bid_size < self.min_order_size or self.base_ask_size < self.min_order_size:
            raise ValueError("base_bid_size and base_ask_size must be >= min_order_size")
        if self.min_tick_size <= 0.0:
            raise ValueError("min_tick_size must be > 0")
        if not (0.0 < self.min_price < self.max_price):
            raise ValueError("price boundaries must satisfy 0 < min_price < max_price")
        if not (0.0 < self.soft_inventory_ratio <= 1.0):
            raise ValueError("soft_inventory_ratio must be in (0, 1]")
        if self.reference_max_inventory <= 0.0:
            raise ValueError("reference_max_inventory must be > 0")


@dataclass(frozen=True)
class RiskConfig:
    """Parameters for inventory limits, order caps, price bounds, and circuit breaker."""

    max_inventory: float = 30.0
    max_order_size: float = 10.0
    max_drawdown: float = 250.0
    max_quote_deviation_pct: float = 0.05
    initial_cash: float = 10000.0
    soft_inventory_ratio: float = 0.60
    min_price: float = 0.01
    max_price: float = 1_000_000.0

    def __post_init__(self) -> None:
        if self.max_inventory <= 0.0:
            raise ValueError("max_inventory must be > 0")
        if self.max_order_size <= 0.0:
            raise ValueError("max_order_size must be > 0")
        if self.max_drawdown <= 0.0:
            raise ValueError("max_drawdown must be > 0")
        if not 0.0 < self.max_quote_deviation_pct < 1.0:
            raise ValueError("max_quote_deviation_pct must be in (0, 1)")
        if not 0.0 < self.soft_inventory_ratio <= 1.0:
            raise ValueError("soft_inventory_ratio must be in (0, 1]")
        if not (0.0 < self.min_price < self.max_price):
            raise ValueError("price boundaries must satisfy 0 < min_price < max_price")


@dataclass(frozen=True)
class SimulationConfig:
    """Parameters for market replay and synthetic adversarial scenarios."""

    default_ticks: int = 200
    seed: int = 42
    maker_fee_bps: float = -0.5
    taker_fee_bps: float = 1.5
    tick_size: float = 0.01
    lot_size: float = 1.0
    initial_mid_price: float = 100.0

    def __post_init__(self) -> None:
        if self.default_ticks < 10:
            raise ValueError("default_ticks must be >= 10")
        if self.tick_size <= 0.0 or self.lot_size <= 0.0:
            raise ValueError("tick_size and lot_size must be > 0")
        if self.initial_mid_price <= 0.0:
            raise ValueError("initial_mid_price must be > 0")


@dataclass(frozen=True)
class MarketGuardConfig:
    """Top-level configuration container for all MarketGuard components."""

    market_data: MarketDataConfig = field(default_factory=MarketDataConfig)
    fair_value: FairValueConfig = field(default_factory=FairValueConfig)
    toxicity: ToxicityConfig = field(default_factory=ToxicityConfig)
    quoting: QuotingConfig = field(default_factory=QuotingConfig)
    risk: RiskConfig = field(default_factory=RiskConfig)
    simulation: SimulationConfig = field(default_factory=SimulationConfig)
    log_level: str = "INFO"
    json_logs: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a plain dictionary."""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> MarketGuardConfig:
        """Construct configuration from a nested dictionary."""
        return cls(
            market_data=MarketDataConfig(**data.get("market_data", {})),
            fair_value=FairValueConfig(**data.get("fair_value", {})),
            toxicity=ToxicityConfig(**data.get("toxicity", {})),
            quoting=QuotingConfig(**data.get("quoting", {})),
            risk=RiskConfig(**data.get("risk", {})),
            simulation=SimulationConfig(**data.get("simulation", {})),
            log_level=str(data.get("log_level", "INFO")),
            json_logs=bool(data.get("json_logs", False)),
        )
