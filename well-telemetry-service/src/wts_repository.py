"""Storage layer: one interface, two implementations.

* `InMemoryRepository` -- for unit tests and local runs without a database.
* `PostgresRepository` -- asyncpg on PostgreSQL, using a TimescaleDB
  hypertable and `time_bucket` when the extension is available (falls
  back to plain tables and `date_bin`).

Readings are keyed by (asset_id, tag, ts), so re-ingesting the same data
is a no-op: ingestion is idempotent, which lets connectors re-read
overlapping windows safely after a failure.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Iterable, Protocol

from wts_auth import Principal

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Reading:
    asset_id: str
    tag: str
    ts: datetime
    value: float


def as_utc(ts: datetime) -> datetime:
    return ts.replace(tzinfo=timezone.utc) if ts.tzinfo is None else ts.astimezone(timezone.utc)


def bucket_start(ts: datetime, bucket: timedelta) -> datetime:
    n = (as_utc(ts) - EPOCH) // bucket
    return EPOCH + n * bucket


class Repository(Protocol):
    async def insert_readings(self, readings: Iterable[Reading]) -> int: ...
    async def series(self, asset_id: str, tag: str, start: datetime, end: datetime) -> list[tuple[datetime, float]]: ...
    async def aggregate(self, asset_id: str, tag: str, bucket: timedelta, start: datetime, end: datetime) -> list[dict]: ...
    async def get_cursor(self, asset_id: str) -> datetime | None: ...
    async def set_cursor(self, asset_id: str, ts: datetime) -> None: ...
    async def principal_for_hash(self, key_hash: str) -> Principal | None: ...
    async def store_key(self, key_hash: str, principal: Principal) -> None: ...


class InMemoryRepository:
    def __init__(self):
        self.readings: dict[tuple[str, str, datetime], float] = {}
        self.cursors: dict[str, datetime] = {}
        self.keys: dict[str, Principal] = {}

    async def insert_readings(self, readings):
        inserted = 0
        for r in readings:
            k = (r.asset_id, r.tag, as_utc(r.ts))
            if k not in self.readings:
                self.readings[k] = float(r.value)
                inserted += 1
        return inserted

    async def series(self, asset_id, tag, start, end):
        start, end = as_utc(start), as_utc(end)
        return sorted((ts, v) for (a, t, ts), v in self.readings.items()
                      if a == asset_id and t == tag and start <= ts < end)

    async def aggregate(self, asset_id, tag, bucket, start, end):
        groups: dict[datetime, list[float]] = {}
        for ts, v in await self.series(asset_id, tag, start, end):
            groups.setdefault(bucket_start(ts, bucket), []).append(v)
        return [{"bucket_start": b, "avg": sum(vs) / len(vs), "min": min(vs), "max": max(vs), "count": len(vs)}
                for b, vs in sorted(groups.items())]

    async def get_cursor(self, asset_id):
        return self.cursors.get(asset_id)

    async def set_cursor(self, asset_id, ts):
        ts = as_utc(ts)
        cur = self.cursors.get(asset_id)
        self.cursors[asset_id] = ts if cur is None else max(cur, ts)

    async def principal_for_hash(self, key_hash):
        return self.keys.get(key_hash)

    async def store_key(self, key_hash, principal):
        self.keys[key_hash] = principal


SCHEMA = """
CREATE TABLE IF NOT EXISTS readings (
    asset_id TEXT NOT NULL,
    tag      TEXT NOT NULL,
    ts       TIMESTAMPTZ NOT NULL,
    value    DOUBLE PRECISION NOT NULL,
    PRIMARY KEY (asset_id, tag, ts)
);
CREATE TABLE IF NOT EXISTS connector_cursors (
    asset_id TEXT PRIMARY KEY,
    last_ts  TIMESTAMPTZ NOT NULL
);
CREATE TABLE IF NOT EXISTS api_keys (
    key_hash TEXT PRIMARY KEY,
    name     TEXT NOT NULL,
    role     TEXT NOT NULL CHECK (role IN ('reader', 'writer', 'admin')),
    assets   TEXT[]
);
"""


class PostgresRepository:
    """asyncpg-backed repository. `pool` is an asyncpg pool."""

    def __init__(self, pool):
        self.pool = pool
        self.timescale = False

    async def init_schema(self):
        async with self.pool.acquire() as conn:
            try:
                await conn.execute("CREATE EXTENSION IF NOT EXISTS timescaledb")
                self.timescale = True
            except Exception:
                self.timescale = False
            await conn.execute(SCHEMA)
            if self.timescale:
                await conn.execute(
                    "SELECT create_hypertable('readings', 'ts', if_not_exists => TRUE, migrate_data => TRUE)")

    async def insert_readings(self, readings):
        rows = list(readings)
        if not rows:
            return 0
        async with self.pool.acquire() as conn:
            res = await conn.fetch(
                """INSERT INTO readings (asset_id, tag, ts, value)
                   SELECT * FROM unnest($1::text[], $2::text[], $3::timestamptz[], $4::float8[])
                   ON CONFLICT DO NOTHING
                   RETURNING 1""",
                [r.asset_id for r in rows], [r.tag for r in rows],
                [as_utc(r.ts) for r in rows], [float(r.value) for r in rows])
        return len(res)

    async def series(self, asset_id, tag, start, end):
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                "SELECT ts, value FROM readings WHERE asset_id=$1 AND tag=$2 AND ts >= $3 AND ts < $4 ORDER BY ts",
                asset_id, tag, as_utc(start), as_utc(end))
        return [(r["ts"], r["value"]) for r in rows]

    async def aggregate(self, asset_id, tag, bucket, start, end):
        bucket_expr = ("time_bucket($1::interval, ts)" if self.timescale
                       else "date_bin($1::interval, ts, TIMESTAMPTZ '1970-01-01 00:00:00+00')")
        async with self.pool.acquire() as conn:
            rows = await conn.fetch(
                f"""SELECT {bucket_expr} AS bucket_start, avg(value) AS avg, min(value) AS min,
                           max(value) AS max, count(*) AS count
                    FROM readings WHERE asset_id=$2 AND tag=$3 AND ts >= $4 AND ts < $5
                    GROUP BY 1 ORDER BY 1""",
                bucket, asset_id, tag, as_utc(start), as_utc(end))
        return [dict(r) for r in rows]

    async def get_cursor(self, asset_id):
        async with self.pool.acquire() as conn:
            return await conn.fetchval("SELECT last_ts FROM connector_cursors WHERE asset_id=$1", asset_id)

    async def set_cursor(self, asset_id, ts):
        async with self.pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO connector_cursors (asset_id, last_ts) VALUES ($1, $2)
                   ON CONFLICT (asset_id) DO UPDATE
                   SET last_ts = GREATEST(connector_cursors.last_ts, EXCLUDED.last_ts)""",
                asset_id, as_utc(ts))

    async def principal_for_hash(self, key_hash):
        async with self.pool.acquire() as conn:
            row = await conn.fetchrow("SELECT name, role, assets FROM api_keys WHERE key_hash=$1", key_hash)
        if row is None:
            return None
        assets = tuple(row["assets"]) if row["assets"] is not None else None
        return Principal(row["name"], row["role"], assets)

    async def store_key(self, key_hash, principal):
        async with self.pool.acquire() as conn:
            await conn.execute(
                """INSERT INTO api_keys (key_hash, name, role, assets) VALUES ($1, $2, $3, $4)
                   ON CONFLICT (key_hash) DO UPDATE SET name=EXCLUDED.name, role=EXCLUDED.role,
                   assets=EXCLUDED.assets""",
                key_hash, principal.name, principal.role,
                list(principal.assets) if principal.assets is not None else None)
