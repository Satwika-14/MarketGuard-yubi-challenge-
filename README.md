# MarketGuard

## Adversarial-Resilient Automated Market-Making Agent

**Yubi Engineering Campus Challenge – Problem Statement 3**

MarketGuard is a Python-based automated market-making research prototype designed to generate dynamic bid/ask quotes while managing inventory exposure, volatility, and potentially toxic order flow.

It uses an event-driven simulated market to evaluate quoting decisions under normal and adversarial conditions.

## 1. Core Features

- Market data validation and order-book processing.
- Mid-price and fair-value estimation.
- Order-book imbalance calculation.
- Rolling volatility estimation.
- Explainable toxic order-flow detection.
- Toxicity-aware spread and order-size adjustments.
- Directional quote-side restrictions under high toxicity.
- Inventory-aware reservation pricing.
- Dynamic bid/ask spread adjustment.
- Risk limits and quote validation.
- Order placement, modification and cancellation.
- Partial and complete fill simulation.
- Cash, inventory and P&L accounting.
- Six configurable adversarial market scenarios.
- In-sample and out-of-sample evaluation.
- Streamlit monitoring dashboard.
- Automated unit, edge-case and invariant tests.

## 2. Technology Stack

| Component | Technology |
|---|---|
| Programming language | Python 3.12 |
| Numerical processing | NumPy |
| Data processing | Pandas |
| Dashboard | Streamlit |
| Charts | Plotly |
| Testing | Pytest |

Dependencies are pinned in `pyproject.toml`.

## 3. Architecture

MarketGuard follows this execution flow:

Market Data  
↓  
Market Data Validation  
↓  
Fair Value Estimation  
↓  
Toxicity and Volatility Analysis  
↓  
Toxicity Response and Risk Management  
↓  
Dynamic Quoting Engine  
↓  
Order Management and Execution  
↓  
P&L and Performance Metrics  
↓  
Dashboard and Benchmark Reports

The strategy and execution modules are separated to make the implementation testable and maintainable.

## 4. Repository Structure

```text
marketguard/
├── README.md
├── SUBMISSION.md
├── ARCHITECTURE.md
├── Makefile
├── run.py
├── pyproject.toml
├── src/
│   └── marketguard/
├── dashboard/
│   └── app.py
├── data/
│   └── sample_market.json
├── tests/
├── docs/
└── artifacts/
```

## 5. Environment Setup

Required:
- Python 3.12.x
- Internet access for initial dependency installation

Create a virtual environment:

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Install pinned project dependencies:

```powershell
python -m pip install -e ".[dev]"
```

If PowerShell blocks environment activation, use:

```powershell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

## 6. One-Command Execution

From the repository root, after dependency installation:

```powershell
python run.py
```

This command:

1. Runs the sample market replay.
2. Evaluates six in-sample synthetic market scenarios.
3. Evaluates six out-of-sample synthetic market scenarios.
4. Calculates performance metrics.
5. Generates benchmark artifacts.
6. Launches the Streamlit monitoring dashboard.

The execution command does not require manual PYTHONPATH configuration.

On systems with GNU Make installed, the equivalent command is:

```bash
make run
```

The complete evaluation must finish within the Yubi three-minute execution limit on the target environment.

## 7. Automated Testing

Run the complete test suite:

```bash
python -m pytest -v
```

Run dashboard tests separately:

```bash
python -m pytest tests/test_dashboard.py -v
```

Tests cover:

- Fair value calculations.
- Market data validation.
- Toxicity detection and response.
- Quote generation.
- Inventory limits.
- Order lifecycle.
- Partial fills.
- Double-fill prevention.
- Cash and inventory accounting.
- Adversarial market conditions.
- Dashboard integration.

## 8. Dashboard Execution

Launch the dashboard independently:

```bash
python -m streamlit run dashboard/app.py
```

The dashboard monitors simulated market data and execution results. It is not connected to a live exchange.

## 9. Benchmark Outputs

The simulation generates files inside `artifacts/`.

These include:

- `summary.json`
- `simulation_assumptions.json`
- Scenario-specific CSV execution traces.

Metrics include:

- Gross and net P&L.
- Spread capture.
- Adverse-selection cost.
- Fill rate.
- Maximum drawdown.
- Maximum inventory.
- Order and cancellation counts.

All reported trading results are simulation results, not guaranteed live-market returns.

## 10. Known Limitations

The simulator abstracts:

- Exchange FIFO queue priority.
- Network latency and jitter.
- Cancellation races.
- Permanent market impact.
- Full real-exchange order-book dynamics.

Official Yubi tournament integration requires verification against the actual tournament API and input/output protocol.

MarketGuard currently supports local simulation and evaluation.

## 11. Candidate Details

**Name:** Addagada Lakshmi Satwika

**Institution:** VIT-AP University

**Roll Number:** 23BCE8911

**Selected Problem:** Problem Statement 3 – Adversarial Market-Making Agent

## 12. Submission

The repository URL and frozen Git commit SHA must be updated in `SUBMISSION.md` after the final submission commit is created.