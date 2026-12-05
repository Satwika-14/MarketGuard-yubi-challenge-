
PYTHON ?= python

.PHONY: help run replay test dashboard clean

help:
	@echo "MarketGuard commands:"
	@echo "  make run       - Complete sample and adversarial evaluation"
	@echo "  make replay    - Run sample market replay"
	@echo "  make test      - Run complete automated test suite"
	@echo "  make dashboard - Launch monitoring dashboard"
	@echo "  make clean     - Remove generated artifacts and caches"

run:
	$(PYTHON) run.py

replay:
	$(PYTHON) -m marketguard.main --mode replay --data data/sample_market.json --output-dir artifacts

test:
	$(PYTHON) -m pytest

dashboard:
	$(PYTHON) -m streamlit run dashboard/app.py

clean:
	$(PYTHON) -c "import shutil; [shutil.rmtree(p, ignore_errors=True) for p in ['artifacts', '.pytest_cache', 'src/marketguard/__pycache__', 'tests/__pycache__']]"
