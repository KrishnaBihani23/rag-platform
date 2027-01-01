.PHONY: up down logs migrate migrate-test test test-browser test-e2e lint format shell-db reset-db \
	build-crawler demo-load fe-install fe-dev fe-test fe-build eval-gate eval-baseline \
	eval-export eval-import

-include .env
export

up:
	docker compose up -d --build

## The crawler worker is built FROM the api image, so that must exist first.
build-crawler:
	docker compose build api
	docker compose build worker-crawl

down:
	docker compose down

logs:
	docker compose logs -f

## Runs inside the `api` container so DATABASE_URL/MIGRATION_DATABASE_URL (which use the
## `postgres` service hostname) resolve correctly.
migrate:
	docker compose run --rm api alembic upgrade head

## Applies migrations to the dedicated test database (rag_test), never the dev one.
migrate-test:
	docker compose run --rm -e MIGRATION_DATABASE_URL=$${TEST_MIGRATION_DATABASE_URL} api alembic upgrade head

## The real-worker integration tests need a worker that shares the TEST database
## and broker database - see the worker-test service in docker-compose.yml.
## DATABASE_URL and REDIS_URL are overridden for the test run to match it.
test: migrate-test
	docker compose up -d worker-test
	docker compose run --rm \
		-e DATABASE_URL=$${TEST_DATABASE_URL} \
		-e REDIS_URL=redis://redis:6379/1 \
		-e MIGRATION_DATABASE_URL -e TEST_DATABASE_URL -e TEST_MIGRATION_DATABASE_URL \
		api pytest -v

## Playwright tests need the browser, which only the crawler image has.
test-browser: build-crawler
	docker compose run --rm --no-deps \
		-e DATABASE_URL=$${TEST_DATABASE_URL} \
		-e REDIS_URL=redis://redis:6379/1 \
		-e TEST_DATABASE_URL -e TEST_MIGRATION_DATABASE_URL \
		--entrypoint "" worker-crawl pytest tests/crawler/test_browser.py -m slow -v

## Widget end-to-end tests: a real browser against the running stack (demo
## customer site on :8081 allowed / :8082 not). The API must run on fake models:
## the target recreates it with docker-compose.e2e.yml and restores it afterwards.
test-e2e: build-crawler
	docker compose up -d demo-site demo-customer-site frontend
	docker compose -f docker-compose.yml -f docker-compose.e2e.yml up -d --force-recreate api
	docker compose run --rm --no-deps --entrypoint "" worker-crawl pytest tests/e2e -m e2e -v; \
		status=$$?; docker compose up -d --force-recreate api; exit $$status

## Builds the demo DOCX/PDF and loads the demo knowledge base through the real APIs.
demo-load:
	docker compose up -d demo-site
	docker compose run --rm api python scripts/build_demo_files.py
	docker compose run --rm api python scripts/load_demo_data.py

## Runs the demo dataset and compares it with eval/baseline.json.
## NOT part of `make test`: every run spends real money with the model provider,
## and a gate that bankrupts the project gets switched off within a week. Run it
## deliberately, before a deploy that changes retrieval or generation.
##   make eval-gate DATASET=<uuid>
eval-gate:
	docker compose run --rm api python scripts/eval_gate.py --dataset "$(DATASET)" --label "pre-deploy"

## Exports an approved eval dataset to JSON, so `reset-db` stops destroying it.
## The questions are model-generated and the approvals are human, one item at a
## time; all of it lived only in the dev database.
##   make eval-export DATASET=<uuid> OUT=eval/demo-dataset.json
eval-export:
	docker compose run --rm api python scripts/eval_dataset.py export \
		--dataset "$(DATASET)" --out "$(or $(OUT),eval/demo-dataset.json)"

## Restores an exported dataset. Matching is by question text, so running it
## twice is harmless.
##   make eval-import KB=<uuid> IN=eval/demo-dataset.json
eval-import:
	docker compose run --rm api python scripts/eval_dataset.py import \
		--kb "$(KB)" --in "$(or $(IN),eval/demo-dataset.json)"

## Writes the current numbers to eval/baseline.json, after a deliberate decision
## to accept them. Commit the result.
##   make eval-baseline RUN=<uuid>
eval-baseline:
	docker compose run --rm api python scripts/eval_gate.py --save-baseline --run "$(RUN)"

lint:
	docker compose run --rm api sh -c "ruff check . && ruff format --check . && mypy app/"

format:
	docker compose run --rm api sh -c "ruff check --fix . && ruff format ."

shell-db:
	docker compose exec postgres psql -U rag_app -d $${POSTGRES_DB}

reset-db:
	@echo "WARNING: this deletes the postgres and redis data volumes. Press Ctrl+C within 5s to abort."
	@sleep 5
	docker compose down -v

## --- frontend ---------------------------------------------------------------
## All run inside the node container so a host Node install is not required.

fe-install:
	docker compose run --rm --no-deps frontend npm install

fe-dev:
	docker compose up -d frontend
	docker compose logs -f frontend

fe-test:
	docker compose run --rm --no-deps frontend sh -c "npm run lint && npm run typecheck && npm test"

fe-build:
	docker compose run --rm --no-deps frontend npm run build
