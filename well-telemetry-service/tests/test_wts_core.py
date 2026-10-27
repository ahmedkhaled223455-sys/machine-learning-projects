"""Core tests (no database or web framework needed): physics, anomaly
detection, auth, connector retry/idempotency, in-memory repository,
and parallel simulation."""

import asyncio
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import wts_anomaly as anomaly  # noqa: E402
import wts_simulation as simulation  # noqa: E402
from wts_auth import (AuthError, Forbidden, Principal, authorize,  # noqa: E402
                  generate_key, hash_key, keys_match)
from wts_connector import (Connector, RetryPolicy, TransientSourceError,  # noqa: E402
                       with_retry)
from wts_nodal import (FT, PSI, Well, friction_factor, operating_point,  # noqa: E402
                   optimize_gas_lift, vlp_pwf, vogel_pwf, vogel_rate)
from wts_repository import InMemoryRepository, Reading, bucket_start  # noqa: E402

T0 = datetime(2026, 1, 1, tzinfo=timezone.utc)


# ---------------- physics ----------------

def test_vogel_endpoints_and_inverse():
    w = Well()
    assert vogel_rate(w, 0.0) == pytest.approx(w.qmax_stbd)
    assert vogel_rate(w, w.reservoir_pressure_psi) == pytest.approx(0.0)
    for pwf in (300.0, 1500.0, 3000.0):
        assert vogel_pwf(w, vogel_rate(w, pwf)) == pytest.approx(pwf, rel=1e-9)


def test_friction_factor_laminar_and_turbulent():
    assert friction_factor(1000.0, 1e-4) == pytest.approx(0.064)
    assert friction_factor(1e5, 1e-4) == pytest.approx(0.0185, rel=0.02)   # Colebrook ~0.0185


def test_static_vlp_is_hydrostatic():
    w = Well()
    expected = w.wellhead_pressure_psi + w.liquid_density_kgm3 * 9.81 * w.depth_ft * FT / PSI
    assert vlp_pwf(w, 1e-6, 0.0) == pytest.approx(expected, rel=1e-6)


def test_operating_point_balances_ipr_and_vlp():
    w = Well()
    op = operating_point(w, 1000.0)
    assert op["flowing"]
    assert vlp_pwf(w, op["rate_stbd"], 1000.0) == pytest.approx(vogel_pwf(w, op["rate_stbd"]), abs=0.5)


def test_dead_well_reports_no_flow():
    w = Well(reservoir_pressure_psi=2500.0)       # below the static tubing head
    assert operating_point(w, 0.0)["flowing"] is False


def test_higher_wellhead_pressure_lowers_rate():
    lo = operating_point(Well(wellhead_pressure_psi=100.0), 500.0)["rate_stbd"]
    hi = operating_point(Well(wellhead_pressure_psi=400.0), 500.0)["rate_stbd"]
    assert hi < lo


def test_gas_lift_curve_has_interior_optimum():
    rates = [0, 250, 500, 1000, 1500, 2000, 3000, 4000, 6000, 8000]
    res = optimize_gas_lift({}, rates)
    oil = [c["oil_rate_stbd"] for c in res["curve"]]
    best = int(np.argmax(oil))
    assert 0 < best < len(rates) - 1                       # rises, then friction wins
    assert oil[best] > oil[0] * 2 and oil[-1] < oil[best]


def test_parallel_simulation_matches_serial():
    wells = [{"wellhead_pressure_psi": p} for p in (100.0, 200.0, 300.0)]
    rates = [0, 500, 1500, 3000]
    assert simulation.run_parallel(wells, rates, max_workers=2) == simulation.run_serial(wells, rates)


# ---------------- anomaly detection ----------------

def test_spike_and_stuck_detection():
    rng = np.random.default_rng(0)
    x = 1000 + rng.normal(0, 5, 300)
    x[150] += 120
    x[200:240] = x[199]
    assert 150 in anomaly.robust_spikes(x, window=30, threshold=6)
    assert anomaly.robust_spikes(1000 + rng.normal(0, 5, 300), 30, 6) == []
    runs = anomaly.stuck_runs(x, flat_len=20)
    assert len(runs) == 1 and runs[0][0] == 199 and runs[0][1] == 239


# ---------------- auth ----------------

def test_keys_are_hashed_and_matched():
    k = generate_key()
    h = hash_key(k)
    assert k not in h and len(h) == 64
    assert keys_match(k, h) and not keys_match(k + "x", h)


def test_role_order_and_asset_scope():
    reader = Principal("r", "reader", ("well-A",))
    writer = Principal("w", "writer")
    with pytest.raises(AuthError):
        authorize(None, "reader")
    with pytest.raises(Forbidden):
        authorize(reader, "writer", "well-A")
    with pytest.raises(Forbidden):
        authorize(reader, "reader", "well-B")
    assert authorize(reader, "reader", "well-A") is reader
    assert authorize(writer, "reader", "anything") is writer


# ---------------- repository ----------------

def test_bucket_start_aligns_to_epoch():
    ts = datetime(2026, 1, 1, 13, 47, 5, tzinfo=timezone.utc)
    assert bucket_start(ts, timedelta(hours=1)) == datetime(2026, 1, 1, 13, tzinfo=timezone.utc)
    assert bucket_start(ts, timedelta(minutes=15)) == datetime(2026, 1, 1, 13, 45, tzinfo=timezone.utc)


def test_inmemory_insert_is_idempotent_and_aggregates():
    async def go():
        repo = InMemoryRepository()
        rows = [Reading("w", "p", T0 + timedelta(minutes=i), float(i)) for i in range(120)]
        assert await repo.insert_readings(rows) == 120
        assert await repo.insert_readings(rows[:60]) == 0
        agg = await repo.aggregate("w", "p", timedelta(hours=1), T0, T0 + timedelta(hours=2))
        assert [b["count"] for b in agg] == [60, 60]
        assert agg[0]["avg"] == pytest.approx(29.5) and agg[1]["max"] == 119.0
    asyncio.run(go())


# ---------------- connector ----------------

class FlakySource:
    """Serves a fixed series; fails transiently on chosen calls."""

    def __init__(self, readings, fail_calls=()):
        self.readings = sorted(readings, key=lambda r: r.ts)
        self.fail_calls = set(fail_calls)
        self.calls = 0

    async def fetch(self, asset_id, since, limit):
        self.calls += 1
        if self.calls in self.fail_calls:
            raise TransientSourceError("timeout")
        rows = [r for r in self.readings if r.asset_id == asset_id and (since is None or r.ts >= since)]
        return rows[:limit]


async def _no_sleep(_):
    return None


def test_retry_backoff_and_give_up():
    delays = []

    async def rec(d):
        delays.append(d)

    async def always_fail():
        raise TransientSourceError("down")

    policy = RetryPolicy(attempts=4, base_delay=0.5, max_delay=1.5)
    with pytest.raises(TransientSourceError):
        asyncio.run(with_retry(always_fail, policy, rec))
    assert delays == [0.5, 1.0, 1.5]


def test_connector_survives_failures_and_never_duplicates():
    async def go():
        data = [Reading(a, "tubing_pressure", T0 + timedelta(seconds=10 * i), 500.0 + i)
                for a in ("well-A", "well-B") for i in range(250)]
        src = FlakySource(data, fail_calls={1, 4})
        repo = InMemoryRepository()
        conn = Connector(src, repo, RetryPolicy(attempts=3), batch_limit=100, sleep=_no_sleep)
        total = 0
        for _ in range(4):                                 # repeated polls overlap at the cursor
            for res in await conn.poll_all(["well-A", "well-B"]):
                total += res.inserted
        assert total == 500 and len(repo.readings) == 500
        assert await repo.get_cursor("well-A") == T0 + timedelta(seconds=2490)
    asyncio.run(go())
