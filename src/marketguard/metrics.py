"""Performance metrics, spread/adverse-selection decomposition, and artifact export."""

from __future__ import annotations

import csv
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from marketguard.models import PortfolioState, Side, TickTrace

if TYPE_CHECKING:
    from marketguard.simulator import SimulationResult


SIMULATION_ASSUMPTIONS: dict[str, str] = {
    "matching_model": "Discrete-tick matching against opposing market trades and top-of-book crosses capped by available liquidity.",
    "queue_priority": "FIFO queue position inside resting price levels is abstracted; touches at or beyond resting price fill up to opposing trade/depth liquidity.",
    "latency": "Deterministic single-tick decision-to-execution alignment without stochastic network jitter.",
    "market_impact": "Agent orders do not permanently alter exogenous scenario mid-price trajectories except in competing-MM spread dynamics.",
    "disclaimer": "Simulated performance reflects synthetic/replayed microstructure assumptions and should not be equated with live production exchange returns.",
}


@dataclass(frozen=True)
class PerformanceMetrics:
    """Empirical performance summary for one simulation or replay run."""

    scenario_name: str
    ticks_processed: int
    initial_equity: float
    final_equity: float
    total_pnl: float
    gross_pnl: float
    realized_pnl: float
    unrealized_pnl: float
    fees_paid: float
    spread_capture: float
    adverse_selection_cost: float
    max_drawdown: float
    sharpe_like_ratio: float
    fill_count: int
    fill_rate: float
    orders_placed: int
    orders_modified: int
    orders_cancelled: int
    total_volume: float
    buy_volume: float
    sell_volume: float
    final_inventory: float
    max_abs_inventory: float
    mean_abs_inventory: float
    inventory_exposure_notional: float
    avg_markout: float
    halted: bool
    runtime_seconds: float
    split: str = "in_sample"


def compute_metrics(
    scenario_name: str,
    traces: list[TickTrace],
    portfolio: PortfolioState,
    initial_cash: float,
    runtime_seconds: float,
    markout_horizon: int = 3,
    orders_placed: int = 0,
    orders_modified: int = 0,
    orders_cancelled: int = 0,
    split: str = "in_sample",
) -> PerformanceMetrics:
    """Compute net/gross P&L, spread capture, adverse-selection cost, fill rate, and risk stats."""
    if not traces:
        raise ValueError("Cannot compute metrics from empty trace list")

    final_mid = traces[-1].mid_price
    final_equity = portfolio.mark_to_market_equity(final_mid)
    net_pnl = final_equity - initial_cash
    gross_pnl = net_pnl + portfolio.fees_paid
    unrealized = portfolio.unrealized_pnl(final_mid)
    max_drawdown = max(trace.drawdown for trace in traces)

    pnl_diffs = [
        traces[i].equity - traces[i - 1].equity for i in range(1, len(traces))
    ]
    if len(pnl_diffs) >= 2:
        mean_diff = sum(pnl_diffs) / len(pnl_diffs)
        var_diff = sum((d - mean_diff) ** 2 for d in pnl_diffs) / (len(pnl_diffs) - 1)
        std_diff = math.sqrt(var_diff)
        sharpe_like = (mean_diff / std_diff) * math.sqrt(len(pnl_diffs)) if std_diff > 1e-12 else 0.0
    else:
        sharpe_like = 0.0

    abs_invs = [abs(trace.inventory) for trace in traces]
    max_abs_inv = max(abs_invs)
    mean_abs_inv = sum(abs_invs) / len(abs_invs)
    inv_exposure_notional = sum(abs(t.inventory) * t.mid_price for t in traces) / len(traces)

    buy_vol = sum(f.size for f in portfolio.fills if f.side is Side.BUY)
    sell_vol = sum(f.size for f in portfolio.fills if f.side is Side.SELL)

    # Spread capture: half-spread earned relative to mid at fill time.
    # Adverse selection cost: post-fill mid drift against our position over markout_horizon ticks.
    spread_capture = sum(
        f.side.sign * (f.mid_at_fill - f.price) * f.size for f in portfolio.fills
    )

    ts_to_idx = {trace.timestamp: idx for idx, trace in enumerate(traces)}
    markouts: list[float] = []
    adverse_selection_cost = 0.0
    for fill in portfolio.fills:
        idx = ts_to_idx.get(fill.timestamp)
        if idx is not None and idx + markout_horizon < len(traces):
            future_mid = traces[idx + markout_horizon].mid_price
            markouts.append(fill.side.sign * (future_mid - fill.price))
            adverse_selection_cost += -fill.side.sign * (future_mid - fill.mid_at_fill) * fill.size
    avg_markout = sum(markouts) / len(markouts) if markouts else 0.0

    unique_filled_orders = len({f.order_id for f in portfolio.fills})
    fill_rate = (unique_filled_orders / orders_placed) if orders_placed > 0 else 0.0

    return PerformanceMetrics(
        scenario_name=scenario_name,
        ticks_processed=len(traces),
        initial_equity=initial_cash,
        final_equity=final_equity,
        total_pnl=net_pnl,
        gross_pnl=gross_pnl,
        realized_pnl=portfolio.realized_pnl,
        unrealized_pnl=unrealized,
        fees_paid=portfolio.fees_paid,
        spread_capture=spread_capture,
        adverse_selection_cost=adverse_selection_cost,
        max_drawdown=max_drawdown,
        sharpe_like_ratio=sharpe_like,
        fill_count=len(portfolio.fills),
        fill_rate=fill_rate,
        orders_placed=orders_placed,
        orders_modified=orders_modified,
        orders_cancelled=orders_cancelled,
        total_volume=buy_vol + sell_vol,
        buy_volume=buy_vol,
        sell_volume=sell_vol,
        final_inventory=portfolio.inventory,
        max_abs_inventory=max_abs_inv,
        mean_abs_inventory=mean_abs_inv,
        inventory_exposure_notional=inv_exposure_notional,
        avg_markout=avg_markout,
        halted=portfolio.halted,
        runtime_seconds=runtime_seconds,
        split=split,
    )


def export_run_artifacts(results: list[SimulationResult], output_dir: str | Path) -> Path:
    """Persist summary metrics JSON, simulation assumptions, and per-scenario CSV traces."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    summary_payload = [asdict(res.metrics) for res in results]
    (out_path / "summary.json").write_text(
        json.dumps(summary_payload, indent=2),
        encoding="utf-8",
    )
    (out_path / "simulation_assumptions.json").write_text(
        json.dumps(SIMULATION_ASSUMPTIONS, indent=2),
        encoding="utf-8",
    )

    for res in results:
        suffix = "" if res.metrics.split == "in_sample" else f"_{res.metrics.split}"
        csv_path = out_path / f"trace_{res.scenario_name}{suffix}.csv"
        fieldnames = list(asdict(res.traces[0]).keys())
        with csv_path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for trace in res.traces:
                writer.writerow(asdict(trace))

    return out_path
