"""FastAPI service: time-series ingestion, analytics, and gas-lift simulation.

Endpoints (header `X-API-Key` required except /health):
  GET  /health
  POST /v1/assets/{asset_id}/readings                      writer  ingest (idempotent)
  GET  /v1/assets/{asset_id}/series/{tag}/aggregate        reader  time-bucketed stats
  GET  /v1/assets/{asset_id}/series/{tag}/anomalies        reader  spikes + stuck sensor
  POST /v1/simulate/gas-lift                               writer  optimize wells (process pool)
  POST /v1/admin/keys                                      admin   create an API key

Run:  DATABASE_URL=postgresql://... ADMIN_API_KEY=... uvicorn wts_app:app
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timedelta

from fastapi import Depends, FastAPI, Header, HTTPException, Query, Request
from pydantic import BaseModel, Field

import wts_anomaly as anomaly
import wts_simulation as simulation
from wts_auth import AuthError, Forbidden, Principal, authorize, generate_key, hash_key
from wts_repository import InMemoryRepository, PostgresRepository, Reading, as_utc


class ReadingIn(BaseModel):
    tag: str = Field(min_length=1, max_length=64)
    ts: datetime
    value: float


class WellIn(BaseModel):
    reservoir_pressure_psi: float = Field(3500.0, gt=0)
    qmax_stbd: float = Field(2500.0, gt=0)
    wellhead_pressure_psi: float = Field(150.0, ge=0)
    depth_ft: float = Field(8000.0, gt=0)
    tubing_id_in: float = Field(2.441, gt=0)
    liquid_density_kgm3: float = Field(850.0, gt=0)
    liquid_viscosity_cp: float = Field(2.0, gt=0)


class SimulationIn(BaseModel):
    wells: list[WellIn] = Field(min_length=1, max_length=50)
    injection_rates_mscfd: list[float] = Field(min_length=2, max_length=40)


class KeyIn(BaseModel):
    name: str
    role: str = Field(pattern="^(reader|writer|admin)$")
    assets: list[str] | None = None


def create_app(repo=None, executor=None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        pool = None
        if app.state.repo is None:
            dsn = os.environ.get("DATABASE_URL")
            if dsn:
                import asyncpg
                pool = await asyncpg.create_pool(dsn)
                app.state.repo = PostgresRepository(pool)
                await app.state.repo.init_schema()
            else:
                app.state.repo = InMemoryRepository()
        admin_key = os.environ.get("ADMIN_API_KEY")
        if admin_key:
            await app.state.repo.store_key(hash_key(admin_key), Principal("bootstrap-admin", "admin"))
        yield
        if app.state.own_executor and app.state.executor is not None:
            app.state.executor.shutdown()
        if pool is not None:
            await pool.close()

    app = FastAPI(title="Well Telemetry Service", lifespan=lifespan)
    app.state.repo = repo
    app.state.executor = executor
    app.state.own_executor = executor is None

    def get_executor():
        if app.state.executor is None:
            app.state.executor = ProcessPoolExecutor(max_workers=2)
        return app.state.executor

    async def principal(request: Request, x_api_key: str | None = Header(default=None)) -> Principal | None:
        if not x_api_key:
            return None
        return await request.app.state.repo.principal_for_hash(hash_key(x_api_key))

    def require(role: str, scoped: bool = True):
        async def dep(request: Request, p: Principal | None = Depends(principal)) -> Principal:
            asset = request.path_params.get("asset_id") if scoped else None
            try:
                return authorize(p, role, asset)
            except AuthError as e:
                raise HTTPException(401, str(e))
            except Forbidden as e:
                raise HTTPException(403, str(e))
        return dep

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.post("/v1/assets/{asset_id}/readings")
    async def ingest(asset_id: str, body: list[ReadingIn], _: Principal = Depends(require("writer"))):
        if len(body) > 50_000:
            raise HTTPException(413, "batch too large")
        rows = [Reading(asset_id, r.tag, as_utc(r.ts), r.value) for r in body]
        inserted = await app.state.repo.insert_readings(rows)
        return {"received": len(rows), "inserted": inserted}

    @app.get("/v1/assets/{asset_id}/series/{tag}/aggregate")
    async def aggregate(asset_id: str, tag: str, start: datetime, end: datetime,
                        bucket_seconds: int = Query(3600, ge=1, le=86400 * 31),
                        _: Principal = Depends(require("reader"))):
        rows = await app.state.repo.aggregate(asset_id, tag, timedelta(seconds=bucket_seconds), start, end)
        return {"asset_id": asset_id, "tag": tag, "buckets": rows}

    @app.get("/v1/assets/{asset_id}/series/{tag}/anomalies")
    async def anomalies(asset_id: str, tag: str, start: datetime, end: datetime,
                        window: int = Query(30, ge=5, le=1000), threshold: float = Query(6.0, gt=0),
                        flat_len: int = Query(20, ge=3),
                        _: Principal = Depends(require("reader"))):
        pts = await app.state.repo.series(asset_id, tag, start, end)
        values = [v for _, v in pts]
        spikes = anomaly.robust_spikes(values, window, threshold)
        stuck = anomaly.stuck_runs(values, flat_len)
        return {"points": len(pts),
                "spikes": [{"ts": pts[i][0], "value": pts[i][1]} for i in spikes],
                "stuck": [{"start": pts[a][0], "end": pts[b][0]} for a, b in stuck]}

    @app.post("/v1/simulate/gas-lift")
    async def simulate(body: SimulationIn, _: Principal = Depends(require("writer", scoped=False))):
        wells = [w.model_dump() for w in body.wells]
        results = await simulation.run_async(get_executor(), wells, body.injection_rates_mscfd)
        return {"results": results}

    @app.post("/v1/admin/keys", status_code=201)
    async def create_key(body: KeyIn, _: Principal = Depends(require("admin", scoped=False))):
        key = generate_key()
        await app.state.repo.store_key(hash_key(key), Principal(body.name, body.role,
                                                                tuple(body.assets) if body.assets else None))
        return {"api_key": key, "name": body.name, "role": body.role, "assets": body.assets}

    return app


app = create_app()
