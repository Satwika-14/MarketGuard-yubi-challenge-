
"""Run MarketGuard evaluation and launch its dashboard."""

from pathlib import Path
import importlib.util
import subprocess
import sys
import os

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_DIRECTORY = PROJECT_ROOT / "src"
DASHBOARD_FILE = PROJECT_ROOT / "dashboard" / "app.py"


def main() -> int:
    os.chdir(PROJECT_ROOT)
    sys.path.insert(0, str(SRC_DIRECTORY))

    print("=" * 65)
    print("MARKETGUARD - ADVERSARIAL MARKET-MAKING AGENT")
    print("Yubi Engineering Challenge - Problem Statement 3")
    print("=" * 65)

    # Step 1: Run the complete evaluation.
    try:
        from marketguard.main import main as marketguard_main
    except ImportError as exc:
        print(f"Could not import MarketGuard: {exc}")
        print("Install dependencies using: python -m pip install -e .")
        return 1

    print("\n[1/2] Running complete evaluation...\n")

    result = marketguard_main([
        "--mode", "all",
        "--output-dir", "artifacts",
    ])

    if result not in (None, 0):
        print("Evaluation failed. Dashboard was not started.")
        return int(result)

    # Step 2: Validate and launch the dashboard.
    print("\n[2/2] Evaluation completed. Starting dashboard...\n")

    if not DASHBOARD_FILE.is_file() or DASHBOARD_FILE.suffix != ".py":
        print(f"Dashboard Python file not found: {DASHBOARD_FILE}")
        return 1

    if importlib.util.find_spec("streamlit") is None:
        print("Streamlit is not installed.")
        print("Install it using: python -m pip install streamlit")
        return 1

    print(f"Launching: {DASHBOARD_FILE}")
    print("Your browser should open automatically.")
    print("Press Ctrl+C to stop the dashboard.\n")

    return subprocess.call([
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(DASHBOARD_FILE),
    ])


if __name__ == "__main__":
    raise SystemExit(main())
