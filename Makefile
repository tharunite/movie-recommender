PYTHON ?= python3
export PYTHONPATH := src

.PHONY: data eval tune demo similar test

data:
	$(PYTHON) scripts/download_data.py

eval: data
	$(PYTHON) -m reco.cli eval

tune: data
	$(PYTHON) scripts/tune_als.py

demo: data
	$(PYTHON) -m reco.cli recommend --user 42 --k 10

similar: data
	$(PYTHON) -m reco.cli similar --movie "toy story"

test:
	$(PYTHON) tests/test_smoke.py
