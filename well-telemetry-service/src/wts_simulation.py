"""Run gas-lift optimizations for many wells in parallel processes.

Nodal analysis is CPU-bound pure Python, so threads would serialize on
the GIL; a process pool spreads wells across cores. From async code
(the API), work is submitted with `loop.run_in_executor` so the event
loop keeps serving requests while simulations run.
"""

from __future__ import annotations

import asyncio
from concurrent.futures import Executor, ProcessPoolExecutor

from wts_nodal import optimize_gas_lift


def run_serial(wells: list[dict], rates: list[float]) -> list[dict]:
    return [optimize_gas_lift(w, rates) for w in wells]


def run_parallel(wells: list[dict], rates: list[float], max_workers: int = 2) -> list[dict]:
    with ProcessPoolExecutor(max_workers=max_workers) as ex:
        return list(ex.map(optimize_gas_lift, wells, [rates] * len(wells)))


async def run_async(executor: Executor, wells: list[dict], rates: list[float]) -> list[dict]:
    loop = asyncio.get_running_loop()
    futures = [loop.run_in_executor(executor, optimize_gas_lift, w, rates) for w in wells]
    return list(await asyncio.gather(*futures))
