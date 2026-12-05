"""Integration tests verifying the Streamlit dashboard against MarketSimulator."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from marketguard.config import MarketGuardConfig
from marketguard.market_data import load_market_snapshots
from marketguard.simulator import MarketSimulator

DASHBOARD_PATH = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


def test_dashboard_renders_controls_and_matches_actual_engine_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[1])

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()
    assert not at.exception
    assert at.session_state["engine_status"] == "PAUSED"
    assert at.session_state["tick_cursor"] == 1

    # Click "Start / Advance" (advances by default step_batch=10 -> tick_cursor=11).
    start_btn = next(btn for btn in at.button if btn.label == "Start / Advance")
    start_btn.click().run()
    assert not at.exception
    assert at.session_state["engine_status"] == "RUNNING"
    assert at.session_state["tick_cursor"] == 11

    # Verify displayed Net P&L metric matches running the actual MarketSimulator directly.
    cfg = MarketGuardConfig()
    snapshots = load_market_snapshots(Path("data/sample_market.json"))[:11]
    direct_res = MarketSimulator(cfg).run("sample_replay", snapshots, split="replay")
    net_pnl_metric = next(m for m in at.metric if m.label == "Net P&L")
    assert net_pnl_metric.value == f"${direct_res.metrics.total_pnl:+.2f}"

    # Pause preserves cursor and sets status to PAUSED.
    pause_btn = next(btn for btn in at.button if btn.label == "Pause")
    pause_btn.click().run()
    assert not at.exception
    assert at.session_state["engine_status"] == "PAUSED"
    assert at.session_state["tick_cursor"] == 11

    # Reset restores cursor to 1.
    reset_btn = next(btn for btn in at.button if btn.label == "Reset")
    reset_btn.click().run()
    assert not at.exception
    assert at.session_state["engine_status"] == "PAUSED"
    assert at.session_state["tick_cursor"] == 1


def test_dashboard_saved_artifacts_mode_renders_gracefully(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(Path(__file__).resolve().parents[1])

    at = AppTest.from_file(DASHBOARD_PATH, default_timeout=15)
    at.run()
    assert not at.exception

    source_radio = at.sidebar.radio[0]
    source_radio.set_value("Saved Artifacts").run()
    assert not at.exception
    assert len(at.metric) >= 7
