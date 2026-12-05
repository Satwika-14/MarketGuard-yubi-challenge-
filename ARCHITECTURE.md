# MarketGuard — System Architecture

> **Status:** Foundation Architecture & Core Pipeline  
> **Scope Note:** `Yubi_Assignment.pdf` was not present in the workspace when this foundation was created. Accordingly, this architecture defines a clean, exchange-agnostic adapter boundary (`MarketFeed` and `ExecutionVenue`) and **does not invent** Yubi's tournament protocol, message schema, or submission endpoint.

---

## 1. Problem Analysis & Design Goals

MarketGuard is an automated market-making agent designed to provide continuous two-sided liquidity (bid/ask quotes) while protecting capital against **adverse selection** (informed traders picking off stale quotes right before a price move) and **inventory risk** (accumulating directional exposure during trends or crashes).

Key engineering goals:
1. **Strict Separation of Strategy and Execution**: Quantitative pricing (`fair_value`, `toxicity`, `risk_manager`, `quoting_engine`) operates purely on immutable market snapshots and portfolio state with zero I/O or exchange coupling.
2. **Configurable & Non-Hardcoded**: All model parameters, risk limits, and simulation knobs live in `config.py` (`MarketGuardConfig`). No rules are tailored to `sample_market.json`.
3. **Deterministic & Testable**: Every component uses explicit dataclasses, typed interfaces, and seeded simulations so unit, edge-case, and invariant tests are reproducible.
4. **Fast End-to-End Execution**: Runs full multi-scenario evaluation well under the 3-minute target.

---

## 2. System Data Flow

```
  [Market Data Source / Simulator]
                 │
                 ▼ (raw tick / JSON / feed)
         market_data.py
       (MarketSnapshot + OBI)
                 │
        ┌────────┴────────┐
        ▼                 ▼
  fair_value.py      toxicity.py
 (FairValueEstimate) (ToxicitySignal)
        └────────┬────────┘
                 ▼
          risk_manager.py
          (RiskDecision)
                 │
                 ▼
         quoting_engine.py
          (QuoteDecision)
                 │
                 ▼
         order_manager.py  ◄──►  [ExecutionVenue / Simulator]
      (Orders, Fills, State)
                 │
                 ▼
            metrics.py
     (PnL, Markout, Drawdown)
                 │
                 ▼
   [CLI Report + Streamlit Dashboard]
```

---

## 3. Module Responsibilities

| Module | Responsibility | Pure / Stateful |
| :--- | :--- | :--- |
| `config.py` | Centralized typed configuration dataclasses (`MarketGuardConfig`, sub-configs) with validation | Pure |
| `models.py` | Domain dataclasses (`OrderBookLevel`, `MarketSnapshot`, `TradePrint`, `Order`, `Fill`, `PortfolioState`, `QuoteDecision`, `RiskDecision`, `ToxicitySignal`, `FairValueEstimate`) | Pure |
| `market_data.py` | Parses, validates, and normalizes L2 order-book snapshots; computes mid-price, spread, microprice, and weighted Order Book Imbalance (OBI) | Pure / Rolling Buffer |
| `fair_value.py` | Estimates fair value from microprice + OBI tilt and updates EWMA log-return volatility | Stateful (estimator) |
| `toxicity.py` | Scores toxic order flow from signed trade imbalance, fill markout deterioration, and depth depletion | Stateful (rolling window) |
| `risk_manager.py` | Enforces max inventory, per-order caps, price-band sanity checks, and drawdown circuit breaker | Pure decision on state |
| `quoting_engine.py` | Computes inventory-skewed reservation price and toxicity-adjusted bid/ask half-spreads, rounded to tick/lot size | Pure |
| `order_manager.py` | Manages resting order lifecycle (`NEW`, `OPEN`, `PARTIALLY_FILLED`, `FILLED`, `CANCELLED`, `REJECTED`), quote diffing, and fill accounting | Stateful |
| `simulator.py` | Simulates realistic and adversarial market regimes (`calm_mean_reverting`, `toxic_informed_sweep`, `flash_crash_recovery`, `latency_arbitrage_burst`) and replays JSON feeds | Stateful |
| `metrics.py` | Computes realized/unrealized P&L, spread capture, adverse-selection markout, max drawdown, turnover, and return-to-volatility ratio | Pure / Aggregator |
| `main.py` | CLI runner for single-file replay or full adversarial benchmark suite; exports JSON/CSV artifacts | Orchestrator |
| `dashboard/app.py` | Streamlit monitoring dashboard visualizing quotes, fair value, inventory, P&L, toxicity, and scenario comparisons | UI |

---

## 4. Mathematical Formulation

### 4.1 Top-of-Book Microprice & Order Book Imbalance (OBI)
Given best bid $(b_1, Q^b_1)$ and best ask $(a_1, Q^a_1)$ with $a_1 > b_1$:
$$m_t = \frac{b_1 + a_1}{2}, \qquad s_t = a_1 - b_1$$
$$p^{\text{micro}}_t = \frac{b_1 Q^a_1 + a_1 Q^b_1}{Q^b_1 + Q^a_1}$$

Across the top $K$ book levels with decay weights $w_i = e^{-\lambda(i-1)}$:
$$\text{OBI}_t = \frac{\sum_{i=1}^K w_i Q^b_i - \sum_{i=1}^K w_i Q^a_i}{\sum_{i=1}^K w_i Q^b_i + \sum_{i=1}^K w_i Q^a_i} \in [-1, 1]$$

### 4.2 Fair Value & EWMA Volatility
Fair value tilts the microprice using bounded OBI pressure scaled by half-spread:
$$\hat{f}_t = p^{\text{micro}}_t + \beta_{\text{obi}} \cdot \text{OBI}_t \cdot \frac{s_t}{2}$$

Log-return volatility is updated via EWMA with decay $\alpha \in (0, 1)$:
$$r_t = \ln\left(\frac{m_t}{m_{t-1}}\right), \qquad \sigma_t^2 = \alpha r_t^2 + (1 - \alpha)\sigma_{t-1}^2$$
and clamped to $[\sigma_{\min}, \sigma_{\max}]$ to handle zero-variance streaks or data gaps safely.

### 4.3 Toxic Order-Flow Score
Toxicity $\tau_t \in [0, 1]$ is a weighted blend of three observable signals:
1. **Trade-Sign Imbalance** ($I^{\text{trade}}_t \in [0, 1]$): normalized absolute net aggressive volume over window $W$.
2. **Adverse Markout Rate** ($M^{\text{adv}}_t \in [0, 1]$): fraction/magnitude of recent fills where mid-price moved against the market maker within horizon $H$.
3. **Liquidity/Jump Shock** ($J_t \in [0, 1]$): normalized jump in return relative to $\sigma_t$ combined with top-of-book depth depletion.

$$\tau_t = \text{clip}\left(w_1 I^{\text{trade}}_t + w_2 M^{\text{adv}}_t + w_3 J_t,\; 0,\; 1\right)$$

### 4.4 Inventory-Aware Reservation Price & Asymmetric Quoting
Following an Avellaneda–Stoikov inspired formulation:
$$r_t = \hat{f}_t - \gamma \cdot \left(\frac{q_t}{Q_{\max}}\right) \cdot (\sigma_t \hat{f}_t) \cdot \sqrt{T}$$
where $q_t$ is current signed inventory, $Q_{\max}$ is maximum inventory limit, $\gamma$ is risk aversion, and $T$ is the effective inventory holding horizon (in ticks). Normalizing inventory by $Q_{\max}$ keeps the reservation skew dimensionally consistent in price units across different asset price scales.

Base half-spread expands with volatility and toxicity:
$$\delta_t = \max\left(\delta_{\min},\; \frac{s_{\text{base}}}{2} + k_{\sigma}(\sigma_t \hat{f}_t) + k_{\tau} \tau_t \hat{f}_t\right)$$

Directional flow skew ($\text{skew}_{\text{flow}} \in [-1, 1]$) widens the exposed side further when informed buying or selling is detected:
- Bid quote: $p^{\text{bid}}_t = \text{floor\_tick}\left(r_t - \delta_t (1 + \kappa \max(0, -\text{skew}_{\text{flow}}))\right)$
- Ask quote: $p^{\text{ask}}_t = \text{ceil\_tick}\left(r_t + \delta_t (1 + \kappa \max(0, +\text{skew}_{\text{flow}}))\right)$

If both sides are active and rounding causes $p^{\text{bid}}_t \ge p^{\text{ask}}_t$, quotes are separated by at least one `tick_size` around $r_t$.

### 4.5 Mark-to-Market P&L & Adverse Selection Markout
Let $C_t$ be cash, $q_t$ be inventory, and $m_t$ be current mid-price:
$$\text{Equity}_t = C_t + q_t m_t$$
$$\text{PnL}_t = \text{Equity}_t - C_0 = \text{RealizedPnL}_t + \text{UnrealizedPnL}_t$$
For a fill at price $p_f$ and side $s \in \{+1\text{ (buy)}, -1\text{ (sell)}\}$, markout at horizon $h$ is:
$$\text{Markout}_{f,h} = s \cdot (m_{t_f + h} - p_f)$$
Negative markout indicates adverse selection (buying right before price drops, or selling right before price rallies).

---

## 5. System Invariants

1. **No Crossed Self-Quotes**: Whenever both bid and ask quotes are emitted, $\text{bid\_price} < \text{ask\_price}$.
2. **Tick & Lot Alignment**: Every emitted order price is an integer multiple of `tick_size` (within floating-point tolerance) and every order quantity is a positive multiple of `lot_size`.
3. **Hard Inventory Bound**: Resting order sizes + current inventory cannot allow fills beyond $[-Q_{\max}, +Q_{\max}]$ under normal risk-checked execution.
4. **Conservation of Cash & Inventory**: $\Delta C = -\sum (\text{side} \cdot \text{qty} \cdot \text{price}) - \text{fees}$ and $\Delta q = \sum (\text{side} \cdot \text{qty})$ across all fills.
5. **Drawdown Circuit Breaker**: Once drawdown exceeds `max_drawdown`, active quoting halts (`allow_bid = False`, `allow_ask = False`) until explicit reset.
6. **Non-Negative Financial Quantities**: Prices, sizes, spreads, volatilities, and `toxicity_score` remain finite and within their valid bounds (`NaN`/`Inf` inputs are rejected or safely guarded).

---

## 6. Edge Cases & Adversarial Scenarios

### Edge Cases Covered
- Crossed or locked external order book ($b_1 \ge a_1$)
- One-sided book (missing bids or missing asks) or zero depth
- Zero volatility (flat market) or sudden price gap
- Inventory exactly at $+Q_{\max}$ or $-Q_{\max}$ (must quote only the inventory-reducing side)
- Partial fills, zero-quantity ticks, and duplicate/out-of-order timestamps
- Minimum tick size larger than theoretical half-spread

### Adversarial Scenarios Modeled
1. **Calm Mean-Reverting** (baseline spread capture)
2. **Toxic Informed Sweep** (informed directional order flow predicting permanent mid-price jumps)
3. **Flash Crash & Recovery** (liquidity evaporation, sharp negative shock, partial rebound)
4. **Latency Arbitrage Burst** (rapid sniping bursts targeting stale resting quotes)

---

## 7. Missing Information for Yubi Tournament Integration

Because `Yubi_Assignment.pdf` was unavailable in the project directory, the following integration details remain open and are isolated behind `MarketFeed` / `ExecutionVenue` interfaces:
1. Exact wire protocol (REST / WebSocket / gRPC / Python callback interface) for Yubi's simulated exchange.
2. Exact order message schema, rate limits, order-cancel cooldowns, and fee/rebate schedule.
3. Tournament scoring weights (e.g., Sharpe vs raw P&L vs inventory penalty vs uptime requirement).
4. Sample dataset schema if Yubi supplies a custom CSV/Parquet/JSON format different from `data/sample_market.json`.

---

## 8. Foundation & Next-Phase Roadmap

- **Phase 1 (Implemented in this foundation)**: Modular Python package, validated dataclasses, config centralization, OBI + microprice + EWMA vol, toxicity detector, inventory-aware quoting engine, risk gate + circuit breaker, stateful order manager, seeded adversarial simulator, metrics engine, CLI runner, Streamlit dashboard, and initial unit/edge/invariant test suite.
- **Phase 2 (Remaining engine refinements)**: Empirical calibration/ablation across wider parameter grids, queue-position / partial-fill realism in simulator, latency-lag simulation tests, and Yubi exchange adapter once `Yubi_Assignment.pdf` specifications are provided.
