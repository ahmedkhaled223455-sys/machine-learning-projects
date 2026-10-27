"""SCADA-style polling connector.

For each asset: read the stored cursor, fetch readings since the cursor
from the source (inclusive, so a crash between insert and cursor update
can never lose data), retry transient failures with exponential backoff,
insert idempotently, then advance the cursor. Assets are polled
concurrently with a bounded semaphore.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime
from typing import Awaitable, Callable, Protocol

from wts_repository import Reading, Repository


class TransientSourceError(Exception):
    """A retryable failure (timeout, dropped connection, rate limit)."""


class Source(Protocol):
    async def fetch(self, asset_id: str, since: datetime | None, limit: int) -> list[Reading]: ...


@dataclass
class RetryPolicy:
    attempts: int = 5
    base_delay: float = 0.5
    max_delay: float = 8.0

    def delay(self, attempt: int) -> float:
        return min(self.base_delay * 2 ** attempt, self.max_delay)


async def with_retry(fn: Callable[[], Awaitable], policy: RetryPolicy, sleep=asyncio.sleep):
    for attempt in range(policy.attempts):
        try:
            return await fn()
        except TransientSourceError:
            if attempt == policy.attempts - 1:
                raise
            await sleep(policy.delay(attempt))


@dataclass
class PollResult:
    asset_id: str
    fetched: int
    inserted: int
    cursor: datetime | None


class Connector:
    def __init__(self, source: Source, repo: Repository, policy: RetryPolicy | None = None,
                 batch_limit: int = 5000, max_concurrency: int = 4, sleep=asyncio.sleep):
        self.source, self.repo = source, repo
        self.policy = policy or RetryPolicy()
        self.batch_limit = batch_limit
        self.sem = asyncio.Semaphore(max_concurrency)
        self.sleep = sleep

    async def poll_asset(self, asset_id: str) -> PollResult:
        async with self.sem:
            since = await self.repo.get_cursor(asset_id)
            rows = await with_retry(lambda: self.source.fetch(asset_id, since, self.batch_limit),
                                    self.policy, self.sleep)
            inserted = await self.repo.insert_readings(rows)
            cursor = since
            if rows:
                cursor = max(r.ts for r in rows)
                await self.repo.set_cursor(asset_id, cursor)
            return PollResult(asset_id, len(rows), inserted, cursor)

    async def poll_all(self, asset_ids: list[str]) -> list[PollResult]:
        return await asyncio.gather(*(self.poll_asset(a) for a in asset_ids))
