"""Integration tests against a real PostgreSQL/TimescaleDB and the FastAPI app.

Skipped unless DATABASE_URL is set and fastapi/asyncpg/httpx are installed
(the project's CI job runs a TimescaleDB service container)."""

import asyncio
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

asyncpg = pytest.importorskip("asyncpg")
httpx = pytest.importorskip("httpx")
pytest.importorskip("fastapi")

DSN = os.environ.get("DATABASE_URL")
if not DSN:
    pytest.skip("DATABASE_URL not set", allow_module_level=True)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from wts_app import create_app  # noqa: E402
from wts_auth import Principal, generate_key, hash_key  # noqa: E402
from wts_connector import Connector, RetryPolicy, TransientSourceError  # noqa: E402
from wts_repository import PostgresRepository, Reading  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


async def fresh_repo():
    pool = await asyncpg.create_pool(DSN)
    async with pool.acquire() as conn:
        await conn.execute("DROP TABLE IF EXISTS readings, connector_cursors, api_keys CASCADE")
    repo = PostgresRepository(pool)
    await repo.init_schema()
    return pool, repo


async def setup_keys(repo):
    keys = {}
    for name, role, assets in (("admin", "admin", None), ("writer", "writer", None),
                               ("reader-A", "reader", ("well-A",))):
        k = generate_key()
        await repo.store_key(hash_key(k), Principal(name, role, assets))
        keys[name] = k
    return keys


def run(scenario):
    async def wrapper():
        pool, repo = await fresh_repo()
        ex = ProcessPoolExecutor(max_workers=2)
        try:
            app = create_app(repo=repo, executor=ex)
            keys = await setup_keys(repo)
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                await scenario(client, repo, keys)
        finally:
            ex.shutdown()
            await pool.close()
    asyncio.run(wrapper())


def H(key):
    return {"X-API-Key": key}


def readings_payload(n, start=T0, step_s=60, base=1000.0):
    return [{"tag": "tubing_pressure", "ts": (start + timedelta(seconds=step_s * i)).isoformat(),
             "value": base + i} for i in range(n)]


def test_timescale_extension_active():
    async def scenario(client, repo, keys):
        assert repo.timescale is True
    run(scenario)


def test_health_and_auth_errors():
    async def scenario(client, repo, keys):
        assert (await client.get("/health")).status_code == 200
        r = await client.post("/v1/assets/well-A/readings", json=readings_payload(1))
        assert r.status_code == 401
        r = await client.post("/v1/assets/well-A/readings", json=readings_payload(1), headers=H("wrong"))
        assert r.status_code == 401
        r = await client.post("/v1/assets/well-A/readings", json=readings_payload(1), headers=H(keys["reader-A"]))
        assert r.status_code == 403                                   # reader cannot write
        r = await client.get("/v1/assets/well-B/series/tubing_pressure/aggregate",
                             params={"start": T0.isoformat(), "end": (T0 + timedelta(hours=1)).isoformat()},
                             headers=H(keys["reader-A"]))
        assert r.status_code == 403                                   # scoped to well-A only
    run(scenario)


def test_ingest_is_idempotent_and_aggregates_match():
    async def scenario(client, repo, keys):
        payload = readings_payload(180)                               # 3 hours of minute data
        r = await client.post("/v1/assets/well-A/readings", json=payload, headers=H(keys["writer"]))
        assert r.json() == {"received": 180, "inserted": 180}
        r = await client.post("/v1/assets/well-A/readings", json=payload[:90], headers=H(keys["writer"]))
        assert r.json() == {"received": 90, "inserted": 0}
        r = await client.get("/v1/assets/well-A/series/tubing_pressure/aggregate",
                             params={"start": T0.isoformat(), "end": (T0 + timedelta(hours=3)).isoformat(),
                                     "bucket_seconds": 3600},
                             headers=H(keys["reader-A"]))
        assert r.status_code == 200
        buckets = r.json()["buckets"]
        assert [b["count"] for b in buckets] == [60, 60, 60]
        assert [b["min"] for b in buckets] == [1000.0, 1060.0, 1120.0]
        assert buckets[1]["avg"] == pytest.approx(1089.5)
    run(scenario)


def test_anomaly_endpoint_finds_spike_and_stuck_sensor():
    async def scenario(client, repo, keys):
        payload = readings_payload(200)
        for i, p in enumerate(payload):
            p["value"] = 1000.0 + (i % 7)                             # normal ripple
        payload[120]["value"] = 1500.0                                # spike
        for i in range(150, 180):
            payload[i]["value"] = 999.0                               # stuck sensor
        await client.post("/v1/assets/well-A/readings", json=payload, headers=H(keys["writer"]))
        r = await client.get("/v1/assets/well-A/series/tubing_pressure/anomalies",
                             params={"start": T0.isoformat(), "end": (T0 + timedelta(hours=4)).isoformat(),
                                     "window": 30, "threshold": 6, "flat_len": 20},
                             headers=H(keys["reader-A"]))
        body = r.json()
        assert body["points"] == 200
        assert any(s["value"] == 1500.0 for s in body["spikes"])
        assert len(body["stuck"]) == 1
    run(scenario)


def test_gas_lift_simulation_endpoint():
    async def scenario(client, repo, keys):
        body = {"wells": [{"wellhead_pressure_psi": 150.0}, {"wellhead_pressure_psi": 300.0}],
                "injection_rates_mscfd": [0, 500, 1000, 1500, 2000, 3000, 4000, 6000]}
        r = await client.post("/v1/simulate/gas-lift", json=body, headers=H(keys["writer"]))
        assert r.status_code == 200
        res = r.json()["results"]
        assert len(res) == 2
        for well in res:
            assert 0 < well["best_injection_mscfd"] < 6000
        assert res[0]["best_oil_rate_stbd"] > res[1]["best_oil_rate_stbd"]   # lower back-pressure, more oil
        r = await client.post("/v1/simulate/gas-lift", json=body, headers=H(keys["reader-A"]))
        assert r.status_code == 403
    run(scenario)


def test_admin_creates_scoped_key():
    async def scenario(client, repo, keys):
        r = await client.post("/v1/admin/keys", json={"name": "ops", "role": "writer", "assets": ["well-C"]},
                              headers=H(keys["admin"]))
        assert r.status_code == 201
        new_key = r.json()["api_key"]
        ok = await client.post("/v1/assets/well-C/readings", json=readings_payload(3), headers=H(new_key))
        assert ok.status_code == 200
        denied = await client.post("/v1/assets/well-A/readings", json=readings_payload(3), headers=H(new_key))
        assert denied.status_code == 403
        r = await client.post("/v1/admin/keys", json={"name": "x", "role": "admin"}, headers=H(keys["writer"]))
        assert r.status_code == 403
    run(scenario)


class FlakySource:
    def __init__(self, readings, fail_calls=()):
        self.readings, self.fail_calls, self.calls = readings, set(fail_calls), 0

    async def fetch(self, asset_id, since, limit):
        self.calls += 1
        if self.calls in self.fail_calls:
            raise TransientSourceError("timeout")
        rows = [r for r in self.readings if r.asset_id == asset_id and (since is None or r.ts >= since)]
        return sorted(rows, key=lambda r: r.ts)[:limit]


def test_connector_end_to_end_with_postgres():
    async def go():
        pool, repo = await fresh_repo()
        try:
            data = [Reading(a, "casing_pressure", T0 + timedelta(seconds=30 * i), 700.0 + i)
                    for a in ("well-A", "well-B", "well-C") for i in range(400)]

            async def no_sleep(_):
                return None
            conn = Connector(FlakySource(data, fail_calls={2, 5}), repo, RetryPolicy(attempts=3),
                             batch_limit=150, sleep=no_sleep)
            for _ in range(4):
                await conn.poll_all(["well-A", "well-B", "well-C"])
            async with pool.acquire() as c:
                assert await c.fetchval("SELECT count(*) FROM readings") == 1200
            assert await repo.get_cursor("well-B") == T0 + timedelta(seconds=30 * 399)
        finally:
            await pool.close()
    asyncio.run(go())
