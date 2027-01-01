<#
.SYNOPSIS
    PowerShell equivalent of the Makefile for Windows dev machines without `make`.
.EXAMPLE
    ./dev.ps1 test
    ./dev.ps1 up
#>

param(
    [Parameter(Position = 0, Mandatory = $true)]
    [ValidateSet("up", "down", "logs", "migrate", "migrate-test", "test", "lint", "format",
        "shell-db", "reset-db", "build-crawler", "test-browser", "test-e2e", "demo-load",
        "fe-install", "fe-dev", "fe-test", "fe-build", "eval-gate", "eval-baseline",
        "eval-export", "eval-import")]
    [string]$Target,

    # The dataset id for eval-gate and eval-export, the run id for eval-baseline,
    # or the knowledge base id for eval-import.
    [Parameter(Position = 1)]
    [string]$Id,

    # The JSON file, for eval-export and eval-import.
    [Parameter(Position = 2)]
    [string]$File = "eval/demo-dataset.json"
)

$ErrorActionPreference = "Stop"

function Import-DotEnv {
    param([string]$Path = ".env")
    if (-not (Test-Path $Path)) { return }
    Get-Content $Path | ForEach-Object {
        $line = $_.Trim()
        if ($line -eq "" -or $line.StartsWith("#")) { return }
        $idx = $line.IndexOf("=")
        if ($idx -lt 1) { return }
        $key = $line.Substring(0, $idx).Trim()
        $value = $line.Substring($idx + 1).Trim()
        [System.Environment]::SetEnvironmentVariable($key, $value, "Process")
    }
}

# Mirrors the Makefile's `-include .env` + `export`: every target sees the same
# environment variables, loaded once up front.
Import-DotEnv

function Invoke-Up { docker compose up -d --build }

function Invoke-Down { docker compose down }

function Invoke-Logs { docker compose logs -f }

# Runs inside the `api` container so DATABASE_URL/MIGRATION_DATABASE_URL (which use
# the `postgres` service hostname) resolve correctly.
function Invoke-Migrate { docker compose run --rm api alembic upgrade head }

# Applies migrations to the dedicated test database (rag_test), never the dev one.
function Invoke-MigrateTest {
    docker compose run --rm -e MIGRATION_DATABASE_URL=$Env:TEST_MIGRATION_DATABASE_URL api alembic upgrade head
}

function Invoke-Test {
    Invoke-MigrateTest
    # The real-worker integration tests need a worker sharing the TEST database and
    # broker database - see the worker-test service in docker-compose.yml.
    docker compose up -d worker-test
    docker compose run --rm `
        -e DATABASE_URL=$Env:TEST_DATABASE_URL `
        -e REDIS_URL=redis://redis:6379/1 `
        -e MIGRATION_DATABASE_URL -e TEST_DATABASE_URL -e TEST_MIGRATION_DATABASE_URL `
        api pytest -v
}

# The crawler worker is built FROM the api image, so that must exist first.
function Invoke-BuildCrawler {
    docker compose build api
    docker compose build worker-crawl
}

# Playwright tests need the browser, which only the crawler image has.
function Invoke-TestBrowser {
    Invoke-BuildCrawler
    docker compose run --rm --no-deps `
        -e DATABASE_URL=$Env:TEST_DATABASE_URL `
        -e REDIS_URL=redis://redis:6379/1 `
        -e TEST_DATABASE_URL -e TEST_MIGRATION_DATABASE_URL `
        --entrypoint "" worker-crawl pytest tests/crawler/test_browser.py -m slow -v
}

# Widget end-to-end tests: a real browser against the running stack. The API is
# recreated on fake models for the run and restored afterwards.
function Invoke-TestE2e {
    Invoke-BuildCrawler
    docker compose up -d demo-site demo-customer-site frontend
    docker compose -f docker-compose.yml -f docker-compose.e2e.yml up -d --force-recreate api
    docker compose run --rm --no-deps --entrypoint "" worker-crawl pytest tests/e2e -m e2e -v
    $status = $LASTEXITCODE
    docker compose up -d --force-recreate api
    exit $status
}

# Builds the demo DOCX/PDF and loads the demo knowledge base through the real APIs.
function Invoke-DemoLoad {
    docker compose up -d demo-site
    docker compose run --rm api python scripts/build_demo_files.py
    docker compose run --rm api python scripts/load_demo_data.py
}

function Invoke-Lint {
    docker compose run --rm api sh -c "ruff check . && ruff format --check . && mypy app/"
}

function Invoke-Format {
    docker compose run --rm api sh -c "ruff check --fix . && ruff format ."
}

function Invoke-ShellDb { docker compose exec postgres psql -U rag_app -d $Env:POSTGRES_DB }

function Invoke-ResetDb {
    Write-Host "WARNING: this deletes the postgres and redis data volumes. Press Ctrl+C within 5s to abort."
    Start-Sleep -Seconds 5
    docker compose down -v
}

# --- frontend: run inside the node container, no host Node install needed ---

function Invoke-FeInstall { docker compose run --rm --no-deps frontend npm install }

function Invoke-FeDev {
    docker compose up -d frontend
    docker compose logs -f frontend
}

function Invoke-FeTest {
    docker compose run --rm --no-deps frontend sh -c "npm run lint && npm run typecheck && npm test"
}

function Invoke-FeBuild { docker compose run --rm --no-deps frontend npm run build }

# Runs the demo dataset and compares it with eval/baseline.json. Deliberately NOT
# part of `dev.ps1 test`: every run spends real money with the model provider.
function Invoke-EvalGate {
    if (-not $Id) { throw "usage: ./dev.ps1 eval-gate <dataset-id>" }
    docker compose run --rm api python scripts/eval_gate.py --dataset $Id --label "pre-deploy"
}

# Exports an approved eval dataset to JSON. It is the most expensive artefact in
# the repository per unit of effort - model-generated questions, human approval
# one item at a time - and it lived only in the dev database, which reset-db
# wipes for unrelated reasons.
function Invoke-EvalExport {
    if (-not $Id) { throw "usage: ./dev.ps1 eval-export <dataset-id> [file]" }
    docker compose run --rm api python scripts/eval_dataset.py export --dataset $Id --out $File
}

# Restores an exported dataset. Matching is by question text, so running it twice
# updates rather than duplicates.
function Invoke-EvalImport {
    if (-not $Id) { throw "usage: ./dev.ps1 eval-import <kb-id> [file]" }
    docker compose run --rm api python scripts/eval_dataset.py import --kb $Id --in $File
}

# Accepts the current numbers as the new baseline. Commit the result.
function Invoke-EvalBaseline {
    if (-not $Id) { throw "usage: ./dev.ps1 eval-baseline <run-id>" }
    docker compose run --rm api python scripts/eval_gate.py --save-baseline --run $Id
}

switch ($Target) {
    "up"           { Invoke-Up }
    "down"         { Invoke-Down }
    "logs"         { Invoke-Logs }
    "migrate"      { Invoke-Migrate }
    "migrate-test" { Invoke-MigrateTest }
    "test"         { Invoke-Test }
    "lint"         { Invoke-Lint }
    "format"       { Invoke-Format }
    "shell-db"     { Invoke-ShellDb }
    "reset-db"     { Invoke-ResetDb }
    "build-crawler" { Invoke-BuildCrawler }
    "test-browser" { Invoke-TestBrowser }
    "test-e2e"     { Invoke-TestE2e }
    "demo-load"    { Invoke-DemoLoad }
    "fe-install"   { Invoke-FeInstall }
    "fe-dev"       { Invoke-FeDev }
    "fe-test"      { Invoke-FeTest }
    "fe-build"     { Invoke-FeBuild }
    "eval-gate"    { Invoke-EvalGate }
    "eval-baseline" { Invoke-EvalBaseline }
    "eval-export"  { Invoke-EvalExport }
    "eval-import"  { Invoke-EvalImport }
}
