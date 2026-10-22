# Commandes Windows du projet
# Usage: .\run.ps1 <action>  (depuis la racine du repo)
param(
    [ValidateSet("test", "test-all", "phase1", "phase2", "phase3", "app", "all", "install-ui", "audit", "load-cdm", "first-run")]
    [string]$Action = "all"
)

$Root = $PSScriptRoot
Set-Location $Root

$Py = Join-Path $Root ".venv\Scripts\python.exe"
$Extras = '.[ui,dev,ingest]'

if (-not (Test-Path $Py)) {
    Write-Error "venv introuvable - lance: py -m venv .venv puis .\run.ps1 install-ui"
    exit 1
}

function Test-VenvOk {
    & $Py --version 2>$null | Out-Null
    return ($LASTEXITCODE -eq 0)
}

if (-not (Test-VenvOk)) {
    Write-Host "venv invalide - recree-le :" -ForegroundColor Yellow
    Write-Host "  Get-Process python,streamlit -ErrorAction SilentlyContinue | Stop-Process -Force" -ForegroundColor Yellow
    Write-Host "  Remove-Item -Recurse -Force .venv; py -m venv .venv; .\run.ps1 install-ui" -ForegroundColor Yellow
    exit 1
}

function Ensure-Pytest {
    & $Py -m pytest --version 2>$null | Out-Null
    if ($LASTEXITCODE -ne 0) {
        Write-Host "pytest manquant - installation des deps..." -ForegroundColor Yellow
        Ensure-AppDeps
    }
}

function Invoke-PythonScript {
    param([string]$Code)
    $Code | & $Py -
}

function Install-StreamlitArmSafe {
    Write-Host "Streamlit Windows ARM (sans pyarrow/httptools)..." -ForegroundColor Yellow
    & $Py -m pip install "streamlit==1.57.0" --no-deps
    if ($LASTEXITCODE -ne 0) { return $false }
    & $Py -m pip install blinker cachetools click packaging pillow protobuf requests tenacity toml typing-extensions watchdog gitpython pydeck altair jsonschema jsonschema-specifications referencing rpds-py gitdb smmap pandas websockets starlette uvicorn python-multipart itsdangerous anyio numpy
    return ($LASTEXITCODE -eq 0)
}

function Test-StreamlitReady {
    & $Py -c "import importlib.util as u; import sys; sys.exit(0 if all(u.find_spec(m) for m in ('streamlit','websockets','duckdb')) else 1)" 2>$null
    return ($LASTEXITCODE -eq 0)
}

function Ensure-AppDeps {
    & $Py -m pip install -e $Extras
    if ($LASTEXITCODE -ne 0) {
        Write-Error "pip install a echoue."
        exit 1
    }
    if (-not (Test-StreamlitReady)) {
        if (-not (Install-StreamlitArmSafe)) {
            Write-Error "Installation Streamlit impossible."
            exit 1
        }
    }
    & $Py -c "import streamlit; print('Streamlit', streamlit.__version__)"
}

function Install-StreamlitDeps {
    Ensure-AppDeps
}

function Run-Tests {
    Ensure-Pytest
    & $Py -m pytest tests/test_pollux_data.py tests/test_pollux_models.py tests/test_pollux_markets.py -v
}

function Run-TestsAll {
    Ensure-Pytest
    & $Py -m pytest tests/ -q
}

function Run-Audit {
    & $Py scripts\audit_db.py
}

function Run-LoadCdm {
    Write-Host "Ferme Streamlit avant le backfill (DuckDB verrouille sinon)." -ForegroundColor Yellow
    & $Py scripts\load_cdm_data.py --players 1200 --all-matches
}

function Run-FirstRun {
    Write-Host "First run: ingestion + stats joueurs (ferme Streamlit avant)." -ForegroundColor Yellow
    & $Py scripts\first_run.py --players 2500 --all-matches
}

function Run-Phase1 {
    Invoke-PythonScript @'
import pollux_data as d
n = d.seed_demo_league_matches()
s = d.calculate_match_stakes("DEMO-League", "2025-09-05", "Alpha FC", "Beta FC")
print("Seeded", n)
print(s.summary)
'@
}

function Run-Phase2 {
    Invoke-PythonScript @'
from pollux_models import train_and_save_from_csv
m = train_and_save_from_csv()
print("Metrics:", m.get("metrics"))
print("Train:", m.get("train_size"), "Test:", m.get("test_size"))
'@
}

function Run-Phase3 {
    Invoke-PythonScript @'
from pollux_markets import demo_market_bundle, track_dropping_odds_demo
print(demo_market_bundle())
print(track_dropping_odds_demo("demo_fra_arg_2026"))
'@
}

function Run-App {
    Ensure-AppDeps
    Write-Host "Lancement http://localhost:8501 (Ctrl+C pour arreter)" -ForegroundColor Green
    & $Py -m streamlit run app.py --server.port 8501
    if ($LASTEXITCODE -ne 0) {
        Write-Host "Streamlit a quitte avec le code $LASTEXITCODE" -ForegroundColor Red
        exit $LASTEXITCODE
    }
}

Write-Host "PolluxBot CDM | dossier: $Root" -ForegroundColor Cyan

switch ($Action) {
    "install-ui" { Install-StreamlitDeps }
    "test"       { Run-Tests }
    "test-all"   { Run-TestsAll }
    "audit"      { Run-Audit }
    "load-cdm"   { Run-LoadCdm }
    "first-run"  { Run-FirstRun }
    "phase1"     { Run-Phase1 }
    "phase2"     { Run-Phase2 }
    "phase3"     { Run-Phase3 }
    "app"        { Run-App }
    "all"        { Run-TestsAll; Run-Phase1; Run-Phase3 }
}
