.PHONY: start test eval dev-ui
start:      ## Run everything at http://localhost:8000
	./start.sh
test:       ## Unit and headless physics tests
	.venv/bin/python -m pytest -q
eval:       ## Check the configured LLM on the supported commands
	.venv/bin/python scripts/eval_llm.py
dev-ui:     ## Hot-reloading UI at :5173 (needs ./start.sh running)
	cd frontend && npm run dev
