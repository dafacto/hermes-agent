"""The gateway's shared ledger retry worker sends no job's cron identity.

A cron fire whose live send was rejected retryably ("Not connected") records the payload in the
gateway delivery ledger and arms one redelivery worker per bot identity (``_queue_for_live_reconnect``
→ ``GatewayRunner._schedule_flood_redelivery``). asyncio copies the caller's context into that task,
so the worker used to carry the arming fire's identity and send every later row, any job's, as that
fire. The ledger stores no job or execution per row, so a retried row is sent with no identity:
identity-gated platforms refuse it (fail closed) rather than admit it as another job's report.
"""
import asyncio
import os
from types import SimpleNamespace

import pytest

from cron.execution_identity import current_cron_execution, enter_cron_execution, exit_cron_execution
from cron.scheduler_delivery_standalone import _queue_for_live_reconnect
from gateway import delivery_ledger as dl
from gateway.platforms.base import SendResult
from persistence_assembly import profile_scope
from tests.fixtures.storage_holder import raw_holder
from tests.gateway.fixtures.storage_handles import close_storage_handles, storage_handle

CHAT = "42"


@pytest.fixture(autouse=True)
def ledger(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    monkeypatch.setattr(dl, "_owner_stamp", lambda: (os.getpid(), 202))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    # Scale the retry backoff and the timer's slack from seconds to tens of milliseconds.
    monkeypatch.setattr(dl, "_RETRY_BACKOFF_SECONDS", (0.05, 0.05))
    monkeypatch.setattr(dl, "FLOOD_RETRY_SLACK_SECONDS", 0.01)


class _GatedAdapter:
    """Admits a send only inside a cron identity, as the Oi reports platform does, and records which
    job each send was attributed to."""

    _owner_profile = None

    def __init__(self):
        self.seen = []
        self.gateway_runner = None

    async def send(self, chat_id, content, metadata=None):
        execution = current_cron_execution()
        self.seen.append((content, execution.job_id if execution else None))
        if execution is None:
            return SendResult(success=False, error="report lacks exact authorized job identity")
        return SendResult(success=True, message_id=str(len(self.seen)))


def _runner(adapter, *, running=True):
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner._running = running

    async def obligation_adapter(row):
        return adapter

    async def clear_resume_pending(claimed, require_success=True):
        return claimed

    runner._obligation_adapter = obligation_adapter
    runner._clear_resume_pending_for_claimed_obligations = clear_resume_pending
    adapter.gateway_runner = runner
    return runner


def _fire(job_id, content, adapter, loop):
    """One cron fire, on the scheduler's thread, whose live send was rejected before sending."""
    token = enter_cron_execution({"id": job_id, "name": job_id}, f"exec-{job_id}", {"source": "builtin"})
    try:
        target = SimpleNamespace(
            live_error="Not connected", live_retryable=True, platform_name="telegram", chat_id=CHAT,
            thread_id=None, job={"id": job_id}, transport=SimpleNamespace(adapter=adapter), loop=loop,
            where=f"telegram:{CHAT}")
        errors = []
        _queue_for_live_reconnect(target, content, [], errors)
        assert errors and "queued text" in errors[0]
    finally:
        exit_cron_execution(token)


async def _sent(adapter, content, times, timeout=10.0):
    async def wait():
        while sum(sent.endswith(content) for sent, _ in adapter.seen) < times:
            await asyncio.sleep(0.02)
    await asyncio.wait_for(wait(), timeout)


async def _stop(runner):
    runner._running = False
    for wake in list(getattr(runner, "_flood_redelivery_wakes", {}).values()):
        wake.set()
    tasks = list(getattr(runner, "_flood_redelivery_tasks", {}).values())
    await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)


def _state(content):
    with raw_holder(storage_handle(dl._scope().profile_dir))._read_ctx() as conn:
        return conn.execute("SELECT state FROM delivery_obligations WHERE content=?", (content,)).fetchone()[0]


@pytest.mark.asyncio
async def test_the_worker_job_a_armed_sends_job_b_row_without_a_identity():
    loop = asyncio.get_running_loop()
    adapter = _GatedAdapter()
    runner = _runner(adapter)
    try:
        await asyncio.to_thread(_fire, "job-a", "report A", adapter, loop)
        await asyncio.to_thread(_fire, "job-b", "report B", adapter, loop)
        await _sent(adapter, "report B", 1)
        await _sent(adapter, "report A", 1)
    finally:
        await _stop(runner)
    assert len(runner._flood_redelivery_tasks) == 0
    # Neither row went out as job A, the fire that armed the shared worker: both are refused.
    assert {job for _, job in adapter.seen} == {None}
    assert _state("report B") != "delivered" and _state("report A") != "delivered"


@pytest.mark.asyncio
async def test_a_row_from_before_a_restart_is_never_sent_as_a_later_job(monkeypatch):
    loop = asyncio.get_running_loop()
    adapter = _GatedAdapter()
    # The old process: job A's live send is rejected and its row is ledgered; the process dies
    # before any retry runs.
    await asyncio.to_thread(_fire, "job-a", "report A", adapter, loop)
    _runner(adapter, running=False)

    # The replacement process. Its adapter is still connecting when job C fires, so C's rejection
    # arms the shared worker first; then the boot sweep adopts A's row from the dead owner.
    monkeypatch.setattr(dl, "_owner_stamp", lambda: (os.getpid(), 303))
    runner = _runner(adapter)
    try:
        await asyncio.to_thread(_fire, "job-c", "report C", adapter, loop)
        claimed = await asyncio.to_thread(dl.sweep_recoverable)
        assert "report A" in [row["content"] for row in claimed]
        await runner._redeliver_claimed_obligations(claimed)  # the boot send: no identity, refused
        await _sent(adapter, "report A", 2)  # then the worker C armed retries it
        await _sent(adapter, "report C", 1)
    finally:
        await _stop(runner)
    a_sends = [job for sent, job in adapter.seen if sent.endswith("report A")]
    assert a_sends and set(a_sends) == {None}  # never attributed to job C
    assert _state("report A") != "delivered"
