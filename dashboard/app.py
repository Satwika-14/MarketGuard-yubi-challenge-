
"""MarketGuard institutional quantitative monitoring dashboard (Streamlit)."""

from __future__ import annotations

# Make the project's src package accessible to Streamlit.
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIRECTORY = PROJECT_ROOT / "src"

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

import json
import time
from dataclasses import replace
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from marketguard.config import MarketGuardConfig
from marketguard.market_data import (
    MarketDataError,
    MarketDataProcessor,
    load_market_snapshots,
)
from marketguard.models import MarketSnapshot, Order, OrderStatus
from marketguard.simulator import (
    SCENARIO_NAMES,
    MarketSimulator,
    SimulationResult,
    generate_synthetic_scenario,
)


st.set_page_config(
    page_title="MarketGuard Terminal",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ---------------------------------------------------------
# LIGHT THEME STYLING
# ---------------------------------------------------------

st.markdown(
    """
    <style>
    .stApp {
        background-color: #f4f7fb;
        color: #172033;
    }

    .main .block-container {
        max-width: 1500px;
        padding-top: 1.8rem;
        padding-bottom: 2rem;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #ffffff;
        border-right: 1px solid #dbe3ee;
    }

    section[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] [data-testid="stWidgetLabel"] {
        color: #263449 !important;
    }

    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] h4 {
        color: #172033 !important;
    }

    /* Main text */
    h1, h2, h3, h4, h5, p, label,
    [data-testid="stMarkdownContainer"] {
        color: #172033;
    }

    [data-testid="stCaptionContainer"] {
        color: #64748b !important;
    }

    /* Metric cards */
    div[data-testid="stMetric"] {
        background-color: #ffffff;
        border: 1px solid #dbe3ee;
        border-radius: 10px;
        padding: 13px 15px;
        box-shadow: 0 2px 7px rgba(30, 50, 80, 0.045);
    }

    div[data-testid="stMetricLabel"] {
        color: #64748b !important;
        font-size: 0.80rem;
        font-weight: 600;
    }

    div[data-testid="stMetricValue"] {
        color: #14213d !important;
        font-family: "Consolas", "SFMono-Regular", monospace;
        font-size: 1.25rem;
        font-weight: 700;
    }

    div[data-testid="stMetricDelta"] {
        color: #475569 !important;
    }

    /* Section headings */
    .mg-section-title {
        font-size: 0.88rem;
        font-weight: 700;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #1d4ed8;
        border-bottom: 1px solid #dbe3ee;
        padding-bottom: 7px;
        margin-top: 16px;
        margin-bottom: 11px;
    }

    /* Information banner */
    .mg-banner {
        background-color: #eff6ff;
        border: 1px solid #bfdbfe;
        border-left: 5px solid #2563eb;
        border-radius: 8px;
        padding: 11px 15px;
        font-size: 0.88rem;
        color: #1e40af;
        margin-bottom: 15px;
    }

    /* Agent status badge */
    .mg-status-pill {
        display: inline-block;
        padding: 5px 10px;
        border-radius: 6px;
        font-family: "Consolas", monospace;
        font-size: 0.8rem;
        font-weight: 700;
        letter-spacing: 0.04em;
    }

    /* Buttons */
    div.stButton > button {
        background-color: #2563eb;
        color: #ffffff !important;
        border: 1px solid #2563eb;
        border-radius: 7px;
        font-weight: 600;
        min-height: 40px;
    }

    div.stButton > button:hover {
        background-color: #1d4ed8;
        border-color: #1d4ed8;
        color: #ffffff !important;
    }

    div.stButton > button:disabled {
        background-color: #e2e8f0;
        color: #94a3b8 !important;
        border-color: #cbd5e1;
    }

    /* Form fields and dropdowns */
    input, textarea {
        color: #172033 !important;
        background-color: #ffffff !important;
    }

    div[data-baseweb="select"] > div {
        background-color: #ffffff;
        border-color: #cbd5e1;
    }

    div[data-baseweb="select"] * {
        color: #172033 !important;
    }

    /* Sidebar controls */
    div[data-testid="stSlider"] label,
    div[data-testid="stNumberInput"] label,
    div[data-testid="stRadio"] label,
    div[data-testid="stSelectbox"] label {
        color: #334155 !important;
        font-weight: 600;
    }

    /* Charts and tables */
    div[data-testid="stPlotlyChart"] {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 7px;
    }

    div[data-testid="stDataFrame"] {
        background-color: #ffffff;
        border: 1px solid #dbe3ee;
        border-radius: 8px;
    }

    /* Alerts and dividers */
    div[data-testid="stAlert"] {
        border-radius: 8px;
    }

    hr {
        border-color: #e2e8f0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# SESSION STATE
# ---------------------------------------------------------

def _init_session_state() -> None:
    defaults: dict[str, Any] = {
        "engine_status": "PAUSED",
        "tick_cursor": 1,
        "source_signature": "",
        "auto_stream": False,
    }

    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


# ---------------------------------------------------------
# LOAD SAVED RESULTS
# ---------------------------------------------------------

def _load_saved_summary(artifacts_dir: Path) -> pd.DataFrame | None:
    summary_file = artifacts_dir / "summary.json"

    if not summary_file.exists():
        return None

    try:
        data = json.loads(summary_file.read_text(encoding="utf-8"))

        if not isinstance(data, list) or not data:
            return None

        return pd.DataFrame(data)

    except (json.JSONDecodeError, OSError):
        return None


# ---------------------------------------------------------
# LIGHT PLOTLY CHART LAYOUT
# ---------------------------------------------------------

def _build_plotly_layout(
    title: str,
    y_title: str,
    height: int = 290,
) -> dict[str, Any]:

    return {
        "title": {
            "text": title,
            "font": {
                "size": 14,
                "color": "#172033",
            },
        },
        "template": "plotly_white",
        "paper_bgcolor": "#ffffff",
        "plot_bgcolor": "#ffffff",
        "height": height,
        "margin": {
            "l": 48,
            "r": 20,
            "t": 42,
            "b": 38,
        },
        "font": {
            "color": "#334155",
            "family": "Arial, sans-serif",
            "size": 11,
        },
        "xaxis": {
            "title": {
                "text": "Tick",
                "font": {"color": "#334155"},
            },
            "gridcolor": "#e2e8f0",
            "zerolinecolor": "#cbd5e1",
            "tickfont": {"color": "#475569"},
        },
        "yaxis": {
            "title": {
                "text": y_title,
                "font": {"color": "#334155"},
            },
            "gridcolor": "#e2e8f0",
            "zerolinecolor": "#cbd5e1",
            "tickfont": {"color": "#475569"},
        },
        "legend": {
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.02,
            "x": 0.0,
            "font": {
                "size": 10,
                "color": "#334155",
            },
        },
    }


# ---------------------------------------------------------
# RISK EXPLANATIONS
# ---------------------------------------------------------

def _compute_disabled_reasons(
    bid_price: float | None,
    ask_price: float | None,
    halted: bool,
    inventory: float,
    max_inventory: float,
    toxicity_score: float,
    tox_threshold: float,
    book_valid: bool,
    invalid_reason: str | None,
) -> list[str]:

    reasons: list[str] = []

    if halted:
        reasons.append(
            "ALL SIDES DISABLED: Risk drawdown circuit breaker triggered."
        )
        return reasons

    if not book_valid:
        reasons.append(
            f"ALL SIDES DISABLED: Invalid market state "
            f"({invalid_reason or 'unknown'})."
        )
        return reasons

    if bid_price is None:
        if inventory >= max_inventory - 1e-6:
            reasons.append(
                "BID DISABLED: Max long inventory limit reached."
            )
        elif toxicity_score >= tox_threshold:
            reasons.append(
                "BID DISABLED: High directional sell toxicity breach."
            )
        else:
            reasons.append(
                "BID DISABLED: Risk or boundary constraint."
            )

    if ask_price is None:
        if inventory <= -max_inventory + 1e-6:
            reasons.append(
                "ASK DISABLED: Max short inventory limit reached."
            )
        elif toxicity_score >= tox_threshold:
            reasons.append(
                "ASK DISABLED: High directional buy toxicity breach."
            )
        else:
            reasons.append(
                "ASK DISABLED: Risk or boundary constraint."
            )

    if not reasons:
        reasons.append("None — two-sided quoting active.")

    return reasons


# ---------------------------------------------------------
# ORDER LOG FORMATTER
# ---------------------------------------------------------

def _format_order_log(orders: list[Order]) -> pd.DataFrame:

    if not orders:
        return pd.DataFrame(
            columns=[
                "Order ID",
                "Side",
                "Price",
                "Quantity",
                "Filled",
                "Fill Status",
                "Timestamp",
            ]
        )

    rows = []

    for ord_obj in reversed(orders):
        rows.append(
            {
                "Order ID": ord_obj.order_id,
                "Side": ord_obj.side.value.upper(),
                "Price": round(ord_obj.price, 4),
                "Quantity": round(ord_obj.size, 2),
                "Filled": round(ord_obj.filled_size, 2),
                "Fill Status": ord_obj.status.value.upper(),
                "Timestamp": round(ord_obj.updated_at, 3),
            }
        )

    return pd.DataFrame(rows)


# ---------------------------------------------------------
# STATUS BADGE
# ---------------------------------------------------------

def _render_status_badge(status: str) -> str:

    colors = {
        "RUNNING": ("#dcfce7", "#166534"),
        "PAUSED": ("#dbeafe", "#1d4ed8"),
        "HALTED": ("#fee2e2", "#b91c1c"),
        "COMPLETED": ("#e0e7ff", "#3730a3"),
    }

    bg, fg = colors.get(
        status,
        ("#e2e8f0", "#334155"),
    )

    return (
        f"<span class='mg-status-pill' "
        f"style='background:{bg};color:{fg};'>"
        f"AGENT: {status}</span>"
    )


# ---------------------------------------------------------
# INITIALIZE DASHBOARD
# ---------------------------------------------------------

_init_session_state()

st.markdown(
    "### MarketGuard — Quantitative Market-Making Terminal"
)

st.markdown(
    "<div class='mg-banner'>"
    "SIMULATED / REPLAYED MARKET DATA TERMINAL — "
    "All quotes, fills, and P&L figures come directly from "
    "the deterministic MarketGuard engine; "
    "no live exchange feed or fabricated returns are used."
    "</div>",
    unsafe_allow_html=True,
)


# ---------------------------------------------------------
# SIDEBAR CONFIGURATION
# ---------------------------------------------------------

with st.sidebar:

    st.markdown("#### Feed & Engine Configuration")

    data_source = st.radio(
        "Execution Source",
        ["Live Simulator", "Saved Artifacts"],
        help=(
            "Live Simulator runs the actual MarketGuard engine "
            "tick-by-tick; Saved Artifacts inspects exported runs."
        ),
    )

    scenario = st.selectbox(
        "Market Scenario",
        ["sample_replay", *SCENARIO_NAMES],
    )

    max_inventory = st.slider(
        "Max Inventory Limit",
        10.0,
        60.0,
        30.0,
        5.0,
    )

    inventory_sensitivity = st.slider(
        "Inventory Sensitivity",
        0.000,
        0.020,
        0.005,
        0.001,
        format="%.3f",
    )

    toxicity_factor = st.slider(
        "Toxicity Spread Factor",
        0.00,
        0.30,
        0.12,
        0.02,
        format="%.2f",
    )

    tox_disable_threshold = st.slider(
        "Toxicity Disable Threshold",
        0.40,
        0.95,
        0.70,
        0.05,
        format="%.2f",
    )

    num_ticks = st.slider(
        "Scenario Ticks",
        40,
        300,
        150,
        10,
    )

    seed = int(
        st.number_input(
            "Random Seed",
            min_value=1,
            max_value=99999,
            value=42,
            step=1,
        )
    )

    step_batch = st.select_slider(
        "Ticks Per Step / Advance",
        options=[1, 5, 10, 25],
        value=10,
    )


# ---------------------------------------------------------
# SAVED ARTIFACTS MODE
# ---------------------------------------------------------

if data_source == "Saved Artifacts":

    artifacts_dir = Path("artifacts")
    summary_df = _load_saved_summary(artifacts_dir)

    if summary_df is None or summary_df.empty:
        st.warning(
            "No valid `artifacts/summary.json` found. "
            "Run `python -m marketguard.main --mode all` "
            "or switch to **Live Simulator**."
        )
        st.stop()

    selected_idx = st.selectbox(
        "Select Saved Run",
        options=list(range(len(summary_df))),
        format_func=lambda i: (
            f"{summary_df.iloc[i]['scenario_name']} "
            f"({summary_df.iloc[i].get('split', 'in_sample')})"
        ),
    )

    summary_row = summary_df.iloc[selected_idx].to_dict()

    split_val = str(
        summary_row.get("split", "in_sample")
    )

    suffix = (
        ""
        if split_val in ("in_sample", "replay")
        else f"_{split_val}"
    )

    trace_path = (
        artifacts_dir
        / f"trace_{summary_row['scenario_name']}{suffix}.csv"
    )

    if not trace_path.exists():
        st.error(
            f"Missing trace CSV for selected run: `{trace_path}`."
        )
        st.stop()

    trace_df = pd.read_csv(trace_path)

    if trace_df.empty:
        st.warning("Selected trace CSV is empty.")
        st.stop()

    last_row = trace_df.iloc[-1].to_dict()

    st.info(
        f"Inspecting saved simulated artifact `{trace_path.name}` "
        f"({len(trace_df)} ticks, split=`{split_val}`). "
        "Live controls & order-level execution logs "
        "are active in **Live Simulator** mode."
    )

    st.markdown(
        "<div class='mg-section-title'>Performance Summary</div>",
        unsafe_allow_html=True,
    )

    p1, p2, p3, p4, p5, p6, p7 = st.columns(7)

    p1.metric(
        "Net P&L",
        f"${summary_row['total_pnl']:.2f}",
    )

    p2.metric(
        "Realized P&L",
        f"${summary_row['realized_pnl']:.2f}",
    )

    p3.metric(
        "Unrealized P&L",
        f"${summary_row['unrealized_pnl']:.2f}",
    )

    p4.metric(
        "Fill Rate",
        f"{summary_row.get('fill_rate', 0.0):.1%}",
    )

    p5.metric(
        "Spread Capture",
        f"${summary_row.get('spread_capture', 0.0):.2f}",
    )

    p6.metric(
        "Max Drawdown",
        f"${summary_row['max_drawdown']:.2f}",
    )

    p7.metric(
        "Tx Costs",
        f"${summary_row['fees_paid']:.2f}",
    )

    c_a, c_b = st.columns(2)

    with c_a:

        fig_m = go.Figure()

        fig_m.add_trace(
            go.Scatter(
                y=trace_df["mid_price"],
                name="Mid Price",
                line={"color": "#2563eb"},
            )
        )

        fig_m.add_trace(
            go.Scatter(
                y=trace_df["fair_value"],
                name="Fair Value",
                line={
                    "color": "#9333ea",
                    "dash": "dot",
                },
            )
        )

        fig_m.update_layout(
            **_build_plotly_layout(
                "Mid-Price & Fair Value (Simulated)",
                "Price",
            )
        )

        st.plotly_chart(
            fig_m,
            use_container_width=True,
        )

    with c_b:

        fig_p = go.Figure()

        fig_p.add_trace(
            go.Scatter(
                y=trace_df["pnl"],
                name="Net P&L",
                fill="tozeroy",
                line={"color": "#059669"},
            )
        )

        fig_p.update_layout(
            **_build_plotly_layout(
                "P&L Over Time",
                "USD",
            )
        )

        st.plotly_chart(
            fig_p,
            use_container_width=True,
        )

    st.stop()


# ---------------------------------------------------------
# LIVE SIMULATOR MODE
# ---------------------------------------------------------

base_cfg = MarketGuardConfig()

cfg = MarketGuardConfig(
    market_data=base_cfg.market_data,
    fair_value=base_cfg.fair_value,
    toxicity=base_cfg.toxicity,
    quoting=replace(
        base_cfg.quoting,
        inventory_sensitivity=inventory_sensitivity,
        toxicity_factor=toxicity_factor,
        toxicity_disable_threshold=tox_disable_threshold,
        reference_max_inventory=max_inventory,
    ),
    risk=replace(
        base_cfg.risk,
        max_inventory=max_inventory,
    ),
    simulation=replace(
        base_cfg.simulation,
        default_ticks=num_ticks,
        seed=seed,
    ),
)


signature = f"{scenario}|{num_ticks}|{seed}"

if st.session_state.source_signature != signature:

    st.session_state.source_signature = signature
    st.session_state.tick_cursor = 1
    st.session_state.engine_status = "PAUSED"


# ---------------------------------------------------------
# LOAD MARKET DATA
# ---------------------------------------------------------

snapshots: list[MarketSnapshot] = []
data_error: str | None = None

try:

    if scenario == "sample_replay":

        data_file = Path("data/sample_market.json")
        snapshots = load_market_snapshots(data_file)

    else:

        snapshots = generate_synthetic_scenario(
            scenario_name=scenario,
            config=cfg,
            num_ticks=num_ticks,
            seed=seed,
        )

except (MarketDataError, ValueError, OSError) as exc:

    data_error = str(exc)


if data_error is not None or not snapshots:

    st.error(
        f"Market data unavailable: "
        f"{data_error or 'Empty snapshot feed'}"
    )
    st.stop()


total_ticks = len(snapshots)

st.session_state.tick_cursor = max(
    1,
    min(
        int(st.session_state.tick_cursor),
        total_ticks,
    ),
)


# ---------------------------------------------------------
# RUN MARKET SIMULATOR
# ---------------------------------------------------------

sim = MarketSimulator(cfg)

result: SimulationResult = sim.run(
    scenario_name=scenario,
    snapshots=snapshots[: st.session_state.tick_cursor],
    split=(
        "replay"
        if scenario == "sample_replay"
        else "simulated"
    ),
)


is_halted = bool(result.portfolio.halted)

is_completed = (
    st.session_state.tick_cursor >= total_ticks
)

if is_halted:

    st.session_state.engine_status = "HALTED"

elif (
    is_completed
    and st.session_state.engine_status == "RUNNING"
):

    st.session_state.engine_status = "COMPLETED"


# ---------------------------------------------------------
# SIMULATION CONTROL BUTTONS
# ---------------------------------------------------------

ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4, ctrl_col5, ctrl_col6 = (
    st.columns([1.2, 1.0, 1.0, 1.0, 1.4, 2.4])
)

can_advance = (
    not is_halted
    and not is_completed
)


with ctrl_col1:

    if st.button(
        "Start / Advance",
        disabled=not can_advance,
        use_container_width=True,
    ):

        st.session_state.engine_status = "RUNNING"

        st.session_state.tick_cursor = min(
            total_ticks,
            st.session_state.tick_cursor + step_batch,
        )

        st.rerun()


with ctrl_col2:

    if st.button(
        "Step +1",
        disabled=not can_advance,
        use_container_width=True,
    ):

        st.session_state.engine_status = "PAUSED"

        st.session_state.tick_cursor = min(
            total_ticks,
            st.session_state.tick_cursor + 1,
        )

        st.rerun()


with ctrl_col3:

    if st.button(
        "Pause",
        disabled=(
            st.session_state.engine_status != "RUNNING"
        ),
        use_container_width=True,
    ):

        st.session_state.engine_status = "PAUSED"
        st.session_state.auto_stream = False

        st.rerun()


with ctrl_col4:

    if st.button(
        "Reset",
        use_container_width=True,
    ):

        st.session_state.tick_cursor = 1
        st.session_state.engine_status = "PAUSED"
        st.session_state.auto_stream = False

        st.rerun()


with ctrl_col5:

    st.session_state.auto_stream = st.checkbox(
        "Auto-Step",
        value=(
            st.session_state.auto_stream
            and can_advance
        ),
        disabled=not can_advance,
        help=(
            "Automatically advance simulation ticks "
            "while RUNNING."
        ),
    )


with ctrl_col6:

    st.markdown(
        f"{_render_status_badge(st.session_state.engine_status)} "
        f"&nbsp; "
        f"<span style='color:#475569;"
        f"font-family:Consolas,monospace;font-size:0.85rem;'>"
        f"Source: "
        f"{'JSON Replay' if scenario == 'sample_replay' else 'Simulated (' + scenario + ')'}"
        f" | Tick {st.session_state.tick_cursor}/{total_ticks}"
        f"</span>",
        unsafe_allow_html=True,
    )


if is_halted:

    st.error(
        "SAFETY HALT: RiskManager drawdown circuit breaker "
        "triggered. Click Reset to resume."
    )


# ---------------------------------------------------------
# EXTRACT MARKET AND ENGINE TELEMETRY
# ---------------------------------------------------------

trace_df = pd.DataFrame(
    [vars(t) for t in result.traces]
)

latest_trace = result.traces[-1]

prev_inv = (
    result.traces[-2].inventory
    if len(result.traces) >= 2
    else 0.0
)

latest_snap = snapshots[
    st.session_state.tick_cursor - 1
]

latest_book = MarketDataProcessor(
    cfg.market_data
).process(latest_snap)

metrics = result.metrics


# ---------------------------------------------------------
# DERIVED DISPLAY FIELDS
# ---------------------------------------------------------

reservation_price = (
    latest_trace.fair_value
    - cfg.quoting.inventory_sensitivity * prev_inv
)

base_spread = cfg.quoting.base_spread

vol_adj = (
    cfg.quoting.volatility_factor
    * latest_trace.volatility
)

tox_adj = (
    cfg.quoting.toxicity_factor
    * latest_trace.toxicity_score
)

effective_spread = (
    latest_trace.ask_price - latest_trace.bid_price
    if (
        latest_trace.bid_price is not None
        and latest_trace.ask_price is not None
    )
    else max(
        cfg.quoting.min_spread,
        latest_snap.tick_size,
        base_spread + vol_adj + tox_adj,
    )
)

spread_adjustment = (
    effective_spread - base_spread
)


# ---------------------------------------------------------
# 1. MARKET OVERVIEW
# ---------------------------------------------------------

st.markdown(
    "<div class='mg-section-title'>"
    "1. Market Overview (Simulated)"
    "</div>",
    unsafe_allow_html=True,
)

m1, m2, m3, m4, m5, m6 = st.columns(6)

m1.metric(
    "Best Bid / Ask",
    (
        f"{latest_book.best_bid:.2f} / "
        f"{latest_book.best_ask:.2f}"
        if (
            latest_book.best_bid
            and latest_book.best_ask
        )
        else "N/A"
    ),
)

m2.metric(
    "Mid-Price",
    f"{latest_trace.mid_price:.4f}",
)

m3.metric(
    "Fair Value",
    f"{latest_trace.fair_value:.4f}",
)

m4.metric(
    "Market Spread",
    (
        f"{latest_book.spread:.4f}"
        if latest_book.spread is not None
        else "N/A"
    ),
)

m5.metric(
    "Order-Book Imbalance",
    f"{latest_trace.obi:+.3f}",
)

m6.metric(
    "Realized Vol",
    f"{latest_trace.volatility:.5f}",
)


# ---------------------------------------------------------
# 2. AGENT STATUS
# 3. LIVE QUOTING
# ---------------------------------------------------------

col_status, col_quoting = st.columns(
    [1.0, 1.5]
)


with col_status:

    st.markdown(
        "<div class='mg-section-title'>"
        "2. Agent Status"
        "</div>",
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2)

    a1.metric(
        "Engine State",
        st.session_state.engine_status,
    )

    a2.metric(
        "Toxicity Score",
        f"{latest_trace.toxicity_score:.3f}",
    )

    a3, a4 = st.columns(2)

    a3.metric(
        "Quoting Mode",
        latest_trace.toxicity_regime.upper(),
    )

    a4.metric(
        "Last Market Update",
        f"{latest_trace.timestamp:.1f}",
    )


with col_quoting:

    st.markdown(
        "<div class='mg-section-title'>"
        "3. Live Quoting"
        "</div>",
        unsafe_allow_html=True,
    )

    q1, q2, q3, q4 = st.columns(4)

    q1.metric(
        "Quote Bid / Qty",
        (
            f"{latest_trace.bid_price:.2f} "
            f"x {latest_trace.bid_size:.0f}"
            if latest_trace.bid_price is not None
            else "DISABLED"
        ),
    )

    q2.metric(
        "Quote Ask / Qty",
        (
            f"{latest_trace.ask_price:.2f} "
            f"x {latest_trace.ask_size:.0f}"
            if latest_trace.ask_price is not None
            else "DISABLED"
        ),
    )

    q3.metric(
        "Reservation Price",
        f"{reservation_price:.4f}",
    )

    q4.metric(
        "Spread Adj (vs Base)",
        f"{spread_adjustment:+.4f}",
    )

    disabled_reasons = _compute_disabled_reasons(
        bid_price=latest_trace.bid_price,
        ask_price=latest_trace.ask_price,
        halted=latest_trace.halted,
        inventory=latest_trace.inventory,
        max_inventory=cfg.risk.max_inventory,
        toxicity_score=latest_trace.toxicity_score,
        tox_threshold=cfg.quoting.toxicity_disable_threshold,
        book_valid=latest_book.is_valid,
        invalid_reason=latest_book.invalid_reason,
    )

    st.caption(
        "Side Gating: "
        + " | ".join(disabled_reasons)
    )


# ---------------------------------------------------------
# 4. INVENTORY AND RISK
# 5. PERFORMANCE
# ---------------------------------------------------------

col_risk, col_perf = st.columns(
    [1.0, 1.6]
)


with col_risk:

    st.markdown(
        "<div class='mg-section-title'>"
        "4. Inventory & Risk"
        "</div>",
        unsafe_allow_html=True,
    )

    inv_util = (
        abs(latest_trace.inventory)
        / cfg.risk.max_inventory
    )

    r1, r2, r3 = st.columns(3)

    r1.metric(
        "Inventory",
        f"{latest_trace.inventory:+.1f}",
    )

    r2.metric(
        "Max Inventory",
        f"{cfg.risk.max_inventory:.1f}",
    )

    r3.metric(
        "Utilization",
        f"{inv_util:.1%}",
    )

    risk_warnings: list[str] = []

    if is_halted:
        risk_warnings.append(
            "CIRCUIT BREAKER HALTED"
        )

    if inv_util >= cfg.risk.soft_inventory_ratio:
        risk_warnings.append(
            f"High inventory utilization ({inv_util:.0%})"
        )

    if (
        latest_trace.toxicity_score
        >= cfg.quoting.toxicity_disable_threshold
    ):
        risk_warnings.append(
            f"High toxicity ({latest_trace.toxicity_score:.2f})"
        )

    if not latest_book.is_valid:
        risk_warnings.append(
            f"Invalid book ({latest_book.invalid_reason})"
        )

    if risk_warnings:

        st.warning(
            "Risk Alerts: "
            + " | ".join(risk_warnings)
        )

    else:

        st.caption(
            "Risk Status: Within all inventory, "
            "drawdown, and book sanity limits."
        )


with col_perf:

    st.markdown(
        "<div class='mg-section-title'>"
        "5. Performance"
        "</div>",
        unsafe_allow_html=True,
    )

    p1, p2, p3, p4 = st.columns(4)

    p1.metric(
        "Net P&L",
        f"${metrics.total_pnl:+.2f}",
    )

    p2.metric(
        "Realized P&L",
        f"${metrics.realized_pnl:+.2f}",
    )

    p3.metric(
        "Unrealized P&L",
        f"${metrics.unrealized_pnl:+.2f}",
    )

    p4.metric(
        "Fill Rate",
        f"{metrics.fill_rate:.1%}",
    )

    p5, p6, p7, p8 = st.columns(4)

    p5.metric(
        "Spread Capture",
        f"${metrics.spread_capture:+.2f}",
    )

    p6.metric(
        "Max Drawdown",
        f"${metrics.max_drawdown:.2f}",
    )

    p7.metric(
        "Transaction Costs",
        f"${metrics.fees_paid:.2f}",
    )

    p8.metric(
        "Orders / Cancels",
        f"{metrics.orders_placed} / "
        f"{metrics.orders_cancelled}",
    )


# ---------------------------------------------------------
# 6. MARKET AND AGENT TELEMETRY
# ---------------------------------------------------------

st.markdown(
    "<div class='mg-section-title'>"
    "6. Market & Agent Telemetry"
    "</div>",
    unsafe_allow_html=True,
)

viz_r1_c1, viz_r1_c2 = st.columns(2)


# Mid-price versus fair value
with viz_r1_c1:

    fig_fv = go.Figure()

    fig_fv.add_trace(
        go.Scatter(
            y=trace_df["mid_price"],
            name="Mid Price",
            line={
                "color": "#2563eb",
                "width": 2,
            },
        )
    )

    fig_fv.add_trace(
        go.Scatter(
            y=trace_df["fair_value"],
            name="Fair Value",
            line={
                "color": "#9333ea",
                "dash": "dot",
                "width": 1.8,
            },
        )
    )

    fig_fv.update_layout(
        **_build_plotly_layout(
            "Mid-Price vs Fair Value",
            "Price",
        )
    )

    st.plotly_chart(
        fig_fv,
        use_container_width=True,
    )


# Bid and ask quote history
with viz_r1_c2:

    fig_q = go.Figure()

    fig_q.add_trace(
        go.Scatter(
            y=trace_df["mid_price"],
            name="Mid Price",
            line={
                "color": "#64748b",
                "width": 1.2,
            },
        )
    )

    fig_q.add_trace(
        go.Scatter(
            y=trace_df["bid_price"],
            name="Bid Quote",
            line={
                "color": "#059669",
                "width": 1.8,
            },
        )
    )

    fig_q.add_trace(
        go.Scatter(
            y=trace_df["ask_price"],
            name="Ask Quote",
            line={
                "color": "#dc2626",
                "width": 1.8,
            },
        )
    )

    fig_q.update_layout(
        **_build_plotly_layout(
            "Bid / Ask Quote History",
            "Price",
        )
    )

    st.plotly_chart(
        fig_q,
        use_container_width=True,
    )


# Second row of charts
viz_r2_c1, viz_r2_c2, viz_r2_c3 = st.columns(3)


# P&L history
with viz_r2_c1:

    fig_pnl = go.Figure()

    fig_pnl.add_trace(
        go.Scatter(
            y=trace_df["pnl"],
            name="Net P&L",
            fill="tozeroy",
            line={"color": "#059669"},
        )
    )

    fig_pnl.update_layout(
        **_build_plotly_layout(
            "P&L Over Time",
            "USD",
            height=250,
        )
    )

    st.plotly_chart(
        fig_pnl,
        use_container_width=True,
    )


# Inventory history
with viz_r2_c2:

    fig_inv = go.Figure()

    fig_inv.add_trace(
        go.Scatter(
            y=trace_df["inventory"],
            name="Inventory",
            line={"color": "#d97706"},
        )
    )

    fig_inv.add_hline(
        y=cfg.risk.max_inventory,
        line_dash="dash",
        line_color="#dc2626",
    )

    fig_inv.add_hline(
        y=-cfg.risk.max_inventory,
        line_dash="dash",
        line_color="#dc2626",
    )

    fig_inv.update_layout(
        **_build_plotly_layout(
            "Inventory History",
            "Units",
            height=250,
        )
    )

    st.plotly_chart(
        fig_inv,
        use_container_width=True,
    )


# Toxicity history
with viz_r2_c3:

    fig_tox = go.Figure()

    fig_tox.add_trace(
        go.Scatter(
            y=trace_df["toxicity_score"],
            name="Toxicity",
            line={"color": "#e11d48"},
        )
    )

    fig_tox.add_hline(
        y=cfg.quoting.toxicity_disable_threshold,
        line_dash="dash",
        line_color="#d97706",
    )

    layout_tox = _build_plotly_layout(
        "Toxicity Score History",
        "Score [0..1]",
        height=250,
    )

    layout_tox["yaxis"]["range"] = [0, 1]

    fig_tox.update_layout(**layout_tox)

    st.plotly_chart(
        fig_tox,
        use_container_width=True,
    )


# ---------------------------------------------------------
# 7. EXECUTION AND ORDER LOG
# ---------------------------------------------------------

st.markdown(
    "<div class='mg-section-title'>"
    "7. Execution & Order Log"
    "</div>",
    unsafe_allow_html=True,
)

orders_df = _format_order_log(
    sim._orders.order_history
)

if orders_df.empty:

    st.caption(
        "No orders placed yet for the current tick window."
    )

else:

    filled_only = st.checkbox(
        "Show Filled / Partially Filled Orders Only",
        value=False,
    )

    display_df = (
        orders_df[
            orders_df["Fill Status"].isin(
                [
                    OrderStatus.FILLED.value.upper(),
                    OrderStatus.PARTIALLY_FILLED.value.upper(),
                ]
            )
        ]
        if filled_only
        else orders_df
    )

    st.dataframe(
        display_df.head(50),
        use_container_width=True,
        hide_index=True,
    )


# ---------------------------------------------------------
# CONTROLLED AUTO-ADVANCE
# ---------------------------------------------------------

if (
    st.session_state.auto_stream
    and st.session_state.engine_status == "RUNNING"
    and can_advance
):

    time.sleep(0.15)

    st.session_state.tick_cursor = min(
        total_ticks,
        st.session_state.tick_cursor + step_batch,
    )

    st.rerun()
