# MarketGuard — Engineering & Interview Notes

## 1. Why Separate Strategy from Execution?
- **Testability**: `fair_value.py`, `toxicity.py`, `risk_manager.py`, and `quoting_engine.py` can be tested with pure data objects without mocking sockets or order books.
- **Safety**: Risk gating happens *before* `QuoteDecision` reaches `order_manager.py`, preventing strategy bugs from bypassing inventory or drawdown caps.
- **Portability**: Swapping the local `SimulatedOrderManager` for a live exchange or Yubi tournament adapter requires zero edits to the pricing math.

## 2. Why Microprice + OBI Instead of Mid-Price Alone?
Mid-price treats $(100.00 \times 1000 \text{ bid}, 100.10 \times 5 \text{ ask})$ identically to balanced books. Microprice shifts fair value toward the thinner side, and multi-level OBI captures deeper queue pressure before trades actually print.

## 3. Why Adverse-Selection (Toxicity) Protection Matters
In classical market making, earning the spread relies on two-sided uninformed flow. Against informed traders (who know the true price is about to move), resting quotes become free options that get picked off on the wrong side. Widening spreads and skewing away from toxic flow trades off fill rate to preserve capital.

## 4. Key Trade-Offs in This Foundation
- **Simplicity vs. Queue Modeling**: The foundation simulator models deterministic price-touch / market-order fills rather than full FIFO queue-position priority, keeping simulation fast and transparent while leaving a clear extension hook for Phase 2.
- **Dataclasses vs. Pydantic**: Standard-library `dataclasses` with `__post_init__` validation avoid extra dependencies and keep runtime overhead negligible.
