PYTHON ?= python3

.PHONY: analysis paper test all

analysis:
	$(PYTHON) stats.py
	$(PYTHON) route.py --lam 0.05

paper:
	$(PYTHON) paper/analysis/analysis.py --data results --out paper/analysis/results.json
	$(PYTHON) paper/analysis/analysis_review.py --data results --out paper/analysis/results_review.json --csv paper/analysis/error_analysis_sample.csv
	$(PYTHON) paper/analysis/make_assets.py --results paper/analysis/results.json --review paper/analysis/results_review.json --out paper

test:
	$(PYTHON) -m pytest -q

all: analysis paper test
