PYTHON ?= python

.PHONY: install generate-data backend-test

install:
	$(PYTHON) -m pip install -r requirements.txt

generate-data:
	$(PYTHON) scripts/generate_wearable_data.py

backend-test:
	pytest tests/backend
