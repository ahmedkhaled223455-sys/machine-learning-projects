# Well telemetry service — FastAPI + asyncpg + TimescaleDB, with physics-based gas-lift simulation

A small production-style backend for oilfield operations: it ingests
well sensor time series, serves time-bucketed analytics and anomaly
checks, runs a physics-based nodal-analysis simulator to optimize gas
lift, and pulls data from a SCADA-style source through a fault-tolerant
connector. Every endpoint is authenticated and authorized by role and
asset.

## Architecture

```
SCADA-style source ──▶ Connector (async, retry + backoff, cursor) ──┐
HTTP clients ──▶ FastAPI ──▶ auth (API key → role, asset scope)     │
                    │                                               ▼
                    ├── ingest / aggregate / anomalies ──▶ Repository (asyncpg)
                    │                                       └─ PostgreSQL + TimescaleDB hypertable
                    └── gas-lift simulation ──▶ ProcessPoolExecutor ──▶ nodal analysis (IPR × VLP)
```

| module | what it does |
|---|---|
| `wts_app.py` | FastAPI app factory: endpoints, auth dependencies, lifespan (asyncpg pool, admin bootstrap, process pool) |
| `wts_repository.py` | One interface, two implementations: in-memory (tests) and asyncpg/PostgreSQL. `readings` is a TimescaleDB hypertable keyed by (asset, tag, ts); batch inserts via `unnest(...) ON CONFLICT DO NOTHING`, so ingestion is idempotent; `time_bucket` aggregation (falls back to `date_bin` without TimescaleDB) |
| `wts_connector.py` | Polls each asset since its stored cursor (inclusive, so a crash between insert and cursor update loses nothing), retries transient failures with exponential backoff, inserts idempotently, advances the cursor; assets polled concurrently with a bounded semaphore |
| `wts_auth.py` | Random API keys shown once, stored as SHA-256 hashes, constant-time comparison; roles reader < writer < admin; optional per-asset scope |
| `wts_nodal.py` | Nodal analysis: Vogel IPR; VLP by marching the tubing with hydrostatic head + Darcy–Weisbach friction (Haaland) and a homogeneous no-slip lift-gas model; stable operating point; gas-lift optimization |
| `wts_simulation.py` | Runs wells in a `ProcessPoolExecutor` (CPU-bound Python; threads would serialize on the GIL); `run_in_executor` keeps the event loop responsive |
| `wts_anomaly.py` | Causal robust z-score spikes (median/MAD of the preceding window) and stuck-sensor runs |

## API

All `/v1` routes need header `X-API-Key`.

| method | route | role | purpose |
|---|---|---|---|
| GET | `/health` | — | liveness |
| POST | `/v1/assets/{asset_id}/readings` | writer | ingest a batch (idempotent; returns received vs inserted) |
| GET | `/v1/assets/{asset_id}/series/{tag}/aggregate` | reader | avg/min/max/count per time bucket |
| GET | `/v1/assets/{asset_id}/series/{tag}/anomalies` | reader | spikes and stuck-sensor runs |
| POST | `/v1/simulate/gas-lift` | writer | optimize injection rate for up to 50 wells in parallel |
| POST | `/v1/admin/keys` | admin | create a key (role + optional asset scope) |

## Physics check

The simulator behaves the way gas-lift wells do: for the default well
(3,500 psi reservoir, 8,000 ft, 2.441 in tubing) production rises from
481 STB/d without lift gas to ~1,985 STB/d near 1,500–2,000 Mscf/d of
injection, then falls as friction dominates — the classic gas-lift
performance curve. The static VLP reproduces the hydrostatic gradient
exactly, and the Haaland friction factor agrees with Colebrook to ~1%.

The model is deliberately simple and documented (no slip, no flow-pattern
maps, no formation gas): a platform demo, not a field-design tool.

## Tests

* `tests/test_wts_core.py` — 15 tests, no database needed: Vogel endpoints and inverse, laminar/turbulent friction, hydrostatic VLP, IPR = VLP at the operating point, dead-well detection, back-pressure sensitivity, interior gas-lift optimum, parallel == serial simulation, spike and stuck-sensor detection, key hashing, role order and asset scoping, epoch-aligned buckets, idempotent in-memory ingest and aggregation, retry/backoff schedule, and a connector run with injected transient failures that stores every reading exactly once. Eight deliberate code mutations (non-idempotent insert, ignored asset scope, flipped role order, no retry, cursor not advanced, friction removed, wrong Vogel coefficients, wrong stuck threshold) are each caught.
* `tests/test_wts_api_db.py` — integration tests in CI against a real TimescaleDB container through the FastAPI app: hypertable active, 401/403 paths, idempotent ingest, bucket aggregates checked against known values, anomaly endpoint, simulation endpoint and role check, admin-issued scoped keys, and the connector end to end with PostgreSQL.
* CI also starts the service with `uvicorn` against TimescaleDB and smoke-tests ingest and authentication over HTTP.

## Run it

```bash
pip install -r requirements.txt
python -m pytest -v tests                       # core tests; API/DB tests skip without DATABASE_URL

docker run -d -p 5432:5432 -e POSTGRES_PASSWORD=postgres timescale/timescaledb:latest-pg16
export DATABASE_URL=postgresql://postgres:postgres@localhost:5432/postgres
export ADMIN_API_KEY=change-me
cd src && uvicorn wts_app:app --reload          # docs at http://localhost:8000/docs
```
