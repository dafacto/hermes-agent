"""Cluster gates on cron's standalone fallback, follow-up to the #125363 merge (#126156):

1. ANY retryable live-lane rejection — not just the reconnect-only ``send_path_degraded``
   string — keeps the payload for redelivery when standalone definitively fails. The adapter's
   ``SendResult.retryable`` verdict rides ``DeliverySendError.send_retryable`` because the
   string alone is ambiguous: Telegram's "Not connected" is retryable while the bot client
   rebuilds and permanent when the fatal is not.
2. A standalone TIMEOUT is never queued: the dispatch shield keeps a timed-out send
   un-cancelled ("the send may still be in flight"), so a post-reconnect replay would
   duplicate it. Possible loss is surfaced loudly instead of certain duplication.
"""

import asyncio
import threading
import time

import pytest

import cron.scheduler_delivery as sd
from gateway import delivery_ledger as dl
from gateway.config import GatewayConfig, Platform
from gateway.platforms.base import SendResult
from persistence_assembly import profile_scope


@pytest.fixture(autouse=True)
def _fresh_ledger(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setattr(dl, "_scope", lambda: profile_scope(home=home))
    monkeypatch.setattr(dl, "ledger_enabled", lambda config=None: True)
    monkeypatch.setattr(sd, "_maybe_mirror_cron_delivery", lambda *a, **k: None)


@pytest.fixture
def gateway_loop():
    loop = asyncio.new_event_loop()
    threading.Thread(target=loop.run_forever, daemon=True).start()
    yield loop
    loop.call_soon_threadsafe(loop.stop)


def _target(loop, *, token="tok"):
    class Transport:
        adapter = type("Adapter", (), {"_owner_profile": "primary"})()
        is_relay = False

        async def send(self, platform, chat_id, content, metadata=None):
            return SendResult(success=False, error="Not connected", retryable=True)

    fields = {name: None for name in sd._TargetDelivery.__dataclass_fields__}
    fields.update(job={"id": "job-1"}, platform=Platform.TELEGRAM, platform_name="telegram",
                  chat_id="-100", thread_id="42", transport=Transport(), config=GatewayConfig(),
                  loop=loop, target_adapters={}, mirror_text="", origin={},
                  pconfig=type("PConfig", (), {"token": token})())
    return sd._TargetDelivery(**fields)


def _run_lanes(t, loop, monkeypatch, *, standalone_outcome, in_flight=False):
    """Live lane (transport rejects "Not connected", retryable) then the standalone lane."""
    standalone_calls = []
    monkeypatch.setattr(
        sd, "_standalone_send",
        lambda t, content, media: (standalone_calls.append(content),
                                   setattr(t, "standalone_in_flight", in_flight))[0] or standalone_outcome)
    target_errors, delivery_errors = [], []
    assert not sd._deliver_via_live_adapter(
        t, "the report", [], target_errors=target_errors, delivery_errors=delivery_errors,
        unverified_targets=[])
    sd._deliver_standalone(t, "the report", [], target_errors, delivery_errors)
    return standalone_calls, delivery_errors


# --- gate 1: any adapter-flagged retryable rejection queues, by verdict not by string --------

def test_retryable_not_connected_rejection_is_queued_for_redelivery(monkeypatch, gateway_loop):
    t = _target(gateway_loop)
    standalone_calls, errors = _run_lanes(
        t, gateway_loop, monkeypatch, standalone_outcome=(None, "You must pass the token from BotFather"))
    assert standalone_calls == ["the report"]  # token-holding worker attempts standalone first
    assert t.live_error == "Not connected" and t.live_retryable is True
    assert any("queued text for telegram:-100:42" in e for e in errors)
    # Not reconnect-only: the row waits one backoff tier rather than hammering the adapter.
    assert dl.sweep_failed_for_runtime("telegram", profile="primary") == []
    claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 120, profile="primary")
    assert [(row["chat_id"], row["content"]) for row in claimed] == [("-100", "the report")]


def test_non_retryable_same_wording_queues_nothing(monkeypatch, gateway_loop):
    """The SAME "Not connected" string with retryable=False (permanent fatal) must not queue —
    the verdict is the adapter's flag, never the text."""
    t = _target(gateway_loop)

    class FatalTransport:
        adapter = type("Adapter", (), {"_owner_profile": "primary"})()
        is_relay = False

        async def send(self, platform, chat_id, content, metadata=None):
            return SendResult(success=False, error="Not connected", retryable=False)

    t.transport = FatalTransport()
    standalone_calls, errors = _run_lanes(
        t, gateway_loop, monkeypatch, standalone_outcome=(None, "definitive failure"))
    assert standalone_calls == ["the report"]
    assert not any("queued" in e for e in errors)
    assert dl.sweep_failed_for_runtime("telegram", profile="primary") == []


# --- gate 2: a standalone timeout is not queued (the send may be in flight) -------------------

def test_standalone_timeout_is_not_queued(monkeypatch, gateway_loop):
    t = _target(gateway_loop)
    standalone_calls, errors = _run_lanes(
        t, gateway_loop, monkeypatch,
        standalone_outcome=(None, "standalone send timed out after 45s (the send may still be in flight)"),
        in_flight=True)
    assert standalone_calls == ["the report"]
    assert not any("queued" in e for e in errors)
    assert dl.sweep_failed_for_runtime("telegram", profile="primary") == []


def test_standalone_send_marks_timeouts_in_flight(monkeypatch):
    """_standalone_send's own timeout arm flags the target in flight (not a definitive failure)."""
    import gateway.outbound.send as smt

    async def _hang(platform, pconfig, chat_id, message, **kwargs):
        await asyncio.Event().wait()  # never set: only the send timeout's cancel ends it

    monkeypatch.setattr(smt, "_send_to_platform", _hang)
    monkeypatch.setattr(sd, "_get_standalone_send_timeout", lambda: 0.05)
    t = _target(None)
    result, err = sd._standalone_send(t, "the report", [])
    assert result is None and "may still be in flight" in err and t.standalone_in_flight is True


def test_telegram_sender_lost_answer_is_not_queued(monkeypatch, gateway_loop):
    """Telegram's own standalone sender can time out after the write and return an error dict well
    inside cron's outer timeout. That answer was lost, not refused, so the report may already be in
    the chat: it must not be queued for a replay."""
    pytest.importorskip("telegram")
    from telegram.error import TimedOut

    import sys

    from gateway.outbound.senders import _plugin_standalone_sender
    sender, _err = _plugin_standalone_sender("telegram")  # the module the registry really calls
    tg_standalone = sys.modules[sender.__module__]

    class _Bot:
        async def send_message(self, **kwargs):
            raise TimedOut("Timed out")

    monkeypatch.setattr(tg_standalone, "_telegram_bot", lambda token, extra=None: _Bot())
    monkeypatch.setattr(tg_standalone, "_telegram_retry_delay", lambda exc, attempt: None)
    t = _target(gateway_loop)
    t.pconfig.extra = {}
    target_errors, delivery_errors = [], []
    assert not sd._deliver_via_live_adapter(
        t, "the report", [], target_errors=target_errors, delivery_errors=delivery_errors,
        unverified_targets=[])
    sd._deliver_standalone(t, "the report", [], target_errors, delivery_errors)
    rows = dl.sweep_failed_for_runtime("telegram", now=time.time() + 600, profile="primary")
    assert rows == [], delivery_errors


def test_standalone_send_definitive_failure_is_not_in_flight(monkeypatch):
    async def _refused(platform, pconfig, chat_id, message, **kwargs):
        return {"error": "You must pass the token from BotFather"}

    import gateway.outbound.send as smt
    monkeypatch.setattr(smt, "_send_to_platform", _refused)
    t = _target(None)
    sd._standalone_send(t, "the report", [])
    # A result-dict error surfaces at the caller; the send itself completed (definitive).
    assert not t.standalone_in_flight


# --- gate 1b: queueing arms the in-process drain timer (#127188 review, Enough1122) -----------

def test_queueing_arms_the_flood_drain_timer(monkeypatch, gateway_loop):
    """Gate 1 widened the enqueue side, but cron never enters the flood worker's two arming
    sites (boot adoption, agent-reply finalizer) — a retryable-marked row on an adapter that
    never reconnects would wait for the next boot's sweep. The enqueue must marshal
    ``_schedule_flood_redelivery`` onto the gateway loop (the worker thread has none)."""
    t = _target(gateway_loop)
    armed = []

    class Runner:
        def _schedule_flood_redelivery(self, platform, *, profile=None):
            armed.append((platform, profile))

    t.transport.adapter.gateway_runner = Runner()
    standalone_calls, errors = _run_lanes(
        t, gateway_loop, monkeypatch, standalone_outcome=(None, "definitive failure"))
    assert standalone_calls == ["the report"]
    assert any("queued text" in e for e in errors)
    # Flush the gateway loop so the call_soon_threadsafe-marshaled arming callback has run.
    asyncio.run_coroutine_threadsafe(asyncio.sleep(0), gateway_loop).result(timeout=5)
    assert armed == [("telegram", "primary")]


@pytest.mark.asyncio
async def test_two_executions_with_identical_text_create_two_rows_and_both_deliver(monkeypatch, gateway_loop):
    """Two distinct executions of one job producing identical text during an outage must keep
    distinct obligation IDs so INSERT OR REPLACE never drops the first execution's row."""
    from gateway.run import GatewayRunner

    for execution_id in ("exec-1", "exec-2"):
        t = _target(gateway_loop)
        t.job = {"id": "job-1", "execution_id": execution_id}
        _run_lanes(t, gateway_loop, monkeypatch, standalone_outcome=(None, "definitive failure"))

    claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 120, profile="primary")
    assert len(claimed) == 2
    assert len({row["obligation_id"] for row in claimed}) == 2
    assert [row["content"] for row in claimed] == ["the report", "the report"]

    delivered = []

    class _Adapter:
        async def send(self, chat_id, content, metadata=None):
            delivered.append((chat_id, content, metadata))
            return SendResult(success=True, message_id=str(len(delivered)))

    adapter = _Adapter()
    runner = object.__new__(GatewayRunner)
    runner._running = True
    runner.adapters = {Platform.TELEGRAM: adapter}
    runner._profile_adapters = {"primary": {Platform.TELEGRAM: adapter}}
    runner._authorization_adapter = lambda platform, profile=None: adapter
    runner._arm_flood_timers_for_waiting_rows = lambda: asyncio.sleep(0)

    assert await runner._redeliver_claimed_obligations(claimed) == 2
    assert len(delivered) == 2


def test_requeueing_same_execution_keeps_one_row_and_missing_execution_id_keeps_legacy_id(monkeypatch, gateway_loop):
    """Re-queuing the same execution with identical text is idempotent (one row), while a job with
    no execution_id preserves the legacy ``job:<id>`` obligation id."""
    for _ in range(2):
        t = _target(gateway_loop)
        t.job = {"id": "job-1", "execution_id": "exec-same"}
        _run_lanes(t, gateway_loop, monkeypatch, standalone_outcome=(None, "definitive failure"))

    claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 120, profile="primary")
    assert len(claimed) == 1

    t_legacy = _target(gateway_loop)
    t_legacy.job = {"id": "job-legacy"}
    _run_lanes(t_legacy, gateway_loop, monkeypatch, standalone_outcome=(None, "definitive failure"))
    legacy_claimed = dl.sweep_failed_for_runtime("telegram", now=time.time() + 120, profile="primary")
    expected = dl.compute_obligation_id("cron:telegram:-100:42", "job:job-legacy", "the report")
    assert [row["obligation_id"] for row in legacy_claimed] == [expected]
