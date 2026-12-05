# Problem 3 – Adversarial Market-Making Agent

**Candidate Name:** Addagada Lakshmi Satwika

**Institution & Roll Identifier:** VIT-AP University | 23BCE8911

**GitHub Repository Link:** https://github.com/Satwika-14/MarketGuard-yubi-challenge-

**Target Commit Hash:** c07e07322645a51d756e107efd514d0ba9e7cfcd      
## 1. Problem Definition

The objective is to build an automated market-making agent that continuously generates buy and sell quotes while seeking spread capture and controlling inventory exposure. The system must reduce vulnerability to adverse selection and toxic order flow under changing and adversarial market conditions.

## 2. Solution Approach with Use Case

MarketGuard processes market snapshots, validates order-book information, estimates fair value and evaluates volatility and order-flow toxicity. Based on these signals and current inventory, it generates dynamic bid and ask quotes.

The toxicity detector evaluates market conditions and produces a response recommendation. This response is integrated into the quoting workflow to adjust spreads, reduce order sizes and restrict quoting on the risk-exposed side when necessary.

The execution engine simulates order placement, modification, cancellation and partial fills. Cash, inventory and performance metrics are updated after executions.

A Streamlit dashboard provides visibility into market conditions, quoting decisions and simulated performance.

The architecture separates pricing, risk management and execution to support maintainability and future exchange integration.

## 3. User Interface Design

The Streamlit dashboard displays market overview, fair value, bid/ask quotes, toxicity, volatility, inventory exposure, P&L, execution history and performance charts.

It monitors simulated market activity rather than a live exchange.

## 4. System Architecture & Technical Approach

The implementation uses Python with modular components for market data, fair value, toxicity detection, toxicity response, risk management, quoting, order execution, simulation and metrics.

Fair value incorporates midpoint and order-book imbalance signals. Rolling volatility and trade-flow indicators estimate potentially toxic conditions.

The toxicity response policy translates detected market conditions into quoting controls. Depending on the detected toxicity level and directional bias, it adjusts quote spreads and order sizes and can disable the risk-exposed quoting side.

Reservation pricing adjusts for inventory, while the quoted spread responds to volatility and toxicity.

The execution engine maintains order states and cash/inventory accounting. NumPy and Pandas support numerical processing, Streamlit and Plotly provide monitoring, and Pytest validates system behaviour.

## 5. Invariants, Concurrency & Edge Conditions

Automated tests cover:

- Inventory limits.
- Valid bid/ask relationships.
- Non-negative prices and quantities.
- Duplicate active orders.
- Double-fill prevention.
- Cash/inventory consistency.
- Invalid and stale market data.
- Tick-size constraints.
- Risk-limit enforcement.

Adversarial cases include sudden price movements, zero liquidity, missing order-book levels, aggressive directional trading, partial fills and repeated cancellation/replacement.

The current simulator processes events sequentially. Exchange-level concurrency and network race conditions are not claimed as implemented.

## 6. Empirical Benchmarks & Performance Metrics

Recorded out-of-sample simulation results:

| Scenario | Net P&L |
|---|---:|
| Normal balanced market | +0.62 |
| High volatility | -32.68 |
| Aggressive informed buyer | -162.24 |
| Aggressive informed seller | -118.17 |
| Sudden market shock | -162.63 |
| Competing market-making agents | -1.65 |

Sample replay net P&L: -9.61.

These results are simulator-specific and demonstrate that the strategy performs differently across market conditions. The negative results in adversarial scenarios indicate remaining exposure to adverse selection and sudden market movements.

The simulator abstracts queue priority, network latency, cancellation races and permanent market impact. These results must not be interpreted as live-market returns.

Environment and simulation assumptions are documented in `artifacts/simulation_assumptions.json`.

## 7. Trade-Off Analysis & Scalability Limits

The prototype uses a single-process event-driven architecture with explainable calculations and bounded rolling statistics.

This simplifies deterministic replay and debugging but does not model distributed execution or exchange-level concurrency.

At ten times the event volume, the event-processing loop and rolling calculations would require profiling and optimization. Incremental data structures, batched processing and a separately isolated execution adapter are possible improvements.

## 8. AI Assistance Audit Log

Antigravity was used for AI-assisted code development, testing and documentation. ChatGPT was used for design review and development guidance. The exact underlying Antigravity model/version was not recorded.

The development testing report documents implementation defects and their corrections:

1. Quote validation initially omitted inventory-headroom checks. Inventory-aware validation was added.
2. Zero-liquidity order books could generate quotes. Quoting was suppressed for empty books.
3. Out-of-bounds prices were clamped, potentially moving quotes across fair value. Unsafe quotes were suppressed instead.

These defects were identified during development testing. The precise model-level provenance of the flawed code was not independently recorded.

---

**Integration Status:** MarketGuard currently provides a local simulation environment. Official Yubi tournament compatibility remains pending verification against the tournament's actual API and execution protocol.