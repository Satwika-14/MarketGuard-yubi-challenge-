# Yubi Tournament Integration Gaps

Because `Yubi_Assignment.pdf` was not present in the workspace, the following specifications must be confirmed before building the live tournament adapter:

1. **Transport & API Protocol**: Whether Yubi exposes a Python SDK callback, REST polling endpoint, or WebSocket stream for order-book snapshots and order placement.
2. **Authentication & Session Lifecycle**: API keys, team identifiers, heartbeat/keepalive requirements, and round start/end signals.
3. **Order Semantics**: Supported order types (limit, IOC, post-only), amend/cancel-replace behavior, rate limits, and minimum resting time.
4. **Fee & Rebate Structure**: Maker rebates, taker fees, and any penalty terms in the tournament scoring function.
5. **Evaluation Dataset Schema**: Exact field names, timestamp units (ms/ns/ISO), and multi-symbol vs. single-symbol tournament rules.
