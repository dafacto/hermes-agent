"""Edge-case and fault-injection regression tests for ``failure_alert_after``."""

from __future__ import annotations

import importlib.util
from unittest.mock import patch

import pytest

from cron import delivery_queue, incidents
import cron.jobs as cron_jobs
import cron.scheduler as sched
from tests.cron.test_failure_alert_after import (
    _make_job,
    _point_stores,
    _run_agent_tick,
    _run_agent_tick_no_drain,
)


# ── Review round 4: HIGH 1, 4, 5 & MED 15, 16 ──────────────────────────────


def test_preflight_enqueue_failure_does_not_permanently_suppress_opted_in_alert(
    monkeypatch, tmp_path, cron_owner,
):
    """HIGH 1: for opted-in jobs (N>1), preflight_alerted must NOT be committed before
    successful handoff; if enqueue raises on run 1, run 2 must still deliver the alert and
    only THEN set preflight_alerted so run 3 stays silent."""
    from hermes_cli.auth_constants import AuthError

    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(id="pf-defer", name="pf defer", provider="openrouter", failure_alert_after=3)
    orig_enqueue = delivery_queue.enqueue
    fail_once = {"active": True}

    def flaky_enqueue(execution_id, jb, content, *, for_failure=False):
        if fail_once["active"] and for_failure:
            fail_once["active"] = False
            raise RuntimeError("deliveries.db locked")
        return orig_enqueue(execution_id, jb, content, for_failure=for_failure)

    def fake_deliver(jb, content, adapters=None, loop=None, *, for_failure=False):
        deliveries.append((content, bool(for_failure)))

    mcp_target = (
        "tools.mcp.discovery.discover_mcp_tools"
        if importlib.util.find_spec("tools.mcp.discovery") is not None
        else "tools.mcp.manager.discover_mcp_tools"
    )
    missing_key = AuthError("No credentials stored for openrouter", provider="openrouter")

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        for tick in range(3):
            stored = cron_jobs.get_job(job["id"])
            with patch("cron.scheduler._hermes_home", tmp_path), \
                 patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
                 patch("hermes_cli.env_loader.load_hermes_dotenv"), \
                 patch("hermes_cli.env_loader.reset_secret_source_cache"), \
                 patch(mcp_target, return_value=[]), \
                 patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=missing_key), \
                 patch("cron.delivery_queue.enqueue", side_effect=flaky_enqueue), \
                 patch("cron.scheduler._deliver_result", side_effect=fake_deliver):
                sched.run_one_job(dict(stored))
                sched.drain_delivery_queue(adapters={}, loop=None)
            if tick == 0:
                assert deliveries == []
                assert not cron_jobs.get_job(job["id"]).get("preflight_alerted"), (
                    "enqueue failure must not commit preflight_alerted"
                )
            elif tick == 1:
                assert len(deliveries) == 1, "run 2 must alert after run 1 enqueue failed"
                assert cron_jobs.get_job(job["id"]).get("preflight_alerted") is True
            else:
                assert len(deliveries) == 1, "run 3 must stay silent once alerted"


def test_default_job_locked_queue_during_settled_outcome_keeps_base_ordering(
    monkeypatch, tmp_path, cron_owner,
):
    """HIGH 4: restoring base ordering in finish_completed_run (mark_job_run BEFORE
    settled_outcome) means a locked queue after a successful enqueue on a default job still
    books last_status='delivery_queued' and failure_streak=0, never 'error' / streak=1."""
    import sqlite3

    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(id="h4-default-order", name="default order")

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        claimed = cron_jobs.claim_job_for_fire(job["id"], return_job=True)
        assert isinstance(claimed, dict) and claimed.get("fire_claim")
        with patch("cron.delivery_outcome.settled_outcome",
                   side_effect=sqlite3.OperationalError("database is locked")):
            _run_agent_tick_no_drain(job["id"], tmp_path, final_response="Report ok")

        stored = cron_jobs.get_job(job["id"])
        assert stored["last_status"] == "delivery_queued"
        assert stored["failure_streak"] == 0
        assert "failure_alert_state" not in stored
        assert deliveries == []


def test_dual_sqlite_enqueue_rejection_on_healthy_run_keeps_success_and_pending_recovery(
    monkeypatch, tmp_path, cron_owner,
):
    """HIGH 5: if SQLite rejects BOTH recovery enqueue and primary enqueue on a healthy run,
    the run must stay successful (last_status='delivery_failed', failure_streak=0), preserve
    pending_recovery, and NOT suppress the next failure streak."""
    import sqlite3

    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(
        id="h5-dual-reject", name="dual reject",
        deliver="slack:reports", failure_alert_after=2,
    )

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 1")
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 2")
        assert len(deliveries) == 1

        # Healthy run while BOTH recovery and primary enqueue raise OperationalError.
        with patch("cron.delivery_queue.enqueue",
                   side_effect=sqlite3.OperationalError("database is locked")):
            _run_agent_tick_no_drain(job["id"], tmp_path, final_response="Important report")

        stored = cron_jobs.get_job(job["id"])
        assert stored["failure_streak"] == 0, f"healthy run must reset streak, got {stored!r}"
        assert stored["last_status"] == "delivery_failed"
        state = stored.get("failure_alert_state") or {}
        assert state.get("pending_recovery"), f"pending_recovery must be preserved: {stored!r}"
        assert not state.get("alert_queued"), "cleared streak must not leave alert_queued=True"

        # When the queue heals, drain delivers the pending recovery once.
        def fake_deliver(jb, content, adapters=None, loop=None, *, for_failure=False):
            deliveries.append((content, bool(for_failure)))

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver):
            sched.drain_delivery_queue(adapters={}, loop=None)
        assert len(deliveries) == 2
        assert "working again" in deliveries[1][0].lower()

        # Next failing streak of 2 must alert normally (not suppressed).
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: new blip 1")
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: new blip 2")
        assert len(deliveries) == 3


def test_config_backend_unavailable_contained_in_crash_handler(monkeypatch, tmp_path):
    """MED 15: ConfigBackendUnavailable (a SystemExit) raised during load_config() inside
    global_failure_alert_after() must not escape _run_one_job_body's crash handler."""
    from cron.failure_alert_threshold import global_failure_alert_after
    from hermes_cli.config_backend import ConfigBackendUnavailable

    _point_stores(monkeypatch, tmp_path)
    job = _make_job(id="med15-cbu", name="cbu containment")

    with cron_jobs.use_cron_store(tmp_path), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("cron.scheduler.run_job", side_effect=ConfigBackendUnavailable("backend down")), \
         patch("hermes_cli.config.load_config", side_effect=ConfigBackendUnavailable("backend down")), \
         patch("hermes_cli.plugins.get_plugin_error_classification", return_value=None), \
         patch("cron.scheduler._deliver_result", return_value=None):
        cron_jobs.save_jobs([job])
        assert global_failure_alert_after() == 1
        result = sched.run_one_job(dict(job))

        assert result is False
        stored = cron_jobs.get_job(job["id"])
        assert stored["last_status"] == "error"
        assert stored["failure_streak"] == 1


def test_external_worker_script_delivery_enqueue_then_send_failure_marks_alert_queued(
    monkeypatch, tmp_path,
):
    """MED 16: an external-worker no_agent script whose failure alert is enqueued via
    enqueue_and_wait and then fails delivery must still record alert_queued=True."""
    _point_stores(monkeypatch, tmp_path)
    job = _make_job(
        id="med16-ext-script", name="ext script", no_agent=True, script="probe.sh",
        failure_alert_after=2, failure_streak=1,
        failure_alert_state={"streak_id": "s-ext", "scheduled_failures": 1, "alert_queued": False},
    )
    exec_id = "ext-script-exec-1"
    job["execution_id"] = exec_id

    def fake_enqueue_and_wait(eid, jb, content, *, for_failure=False, timeout=None):
        delivery_queue.enqueue(eid, jb, content, for_failure=for_failure)
        delivery_queue.drain(lambda *a: "adapter send failed")
        return "adapter send failed"

    with cron_jobs.use_cron_store(tmp_path), \
         monkeypatch.context() as mp, \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("cron.scheduler.run_job", return_value=(False, "out", "", "Script exited with code 1")), \
         patch("cron.delivery_queue.enqueue_and_wait", side_effect=fake_enqueue_and_wait):
        mp.setenv("_HERMES_CRON_EXTERNAL_WORKER", exec_id)
        cron_jobs.save_jobs([job])
        sched.run_one_job(dict(job), adapters=None, loop=None)

        stored = cron_jobs.get_job(job["id"])
        assert stored["failure_streak"] == 2
        assert (stored.get("failure_alert_state") or {}).get("alert_queued") is True


# ── Review round 4: HIGH 2, 3, 6 & MED 14 ──────────────────────────────────


def test_delayed_failure_drain_does_not_resurrect_resolved_incident(
    monkeypatch, tmp_path, cron_owner,
):
    """HIGH 2: 2 identical failures (undrained) -> success -> delayed drain -> 2 identical
    failures MUST still alert on the new streak's 2nd failure (both when drain happens before
    and after the new streak's 1st failure re-opens the incident)."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(id="h2-delayed-drain", name="delayed drain", failure_alert_after=2)

    def fake_deliver(jb, content, adapters=None, loop=None, *, for_failure=False):
        deliveries.append((content, bool(for_failure)))

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        # Streak 1: two identical failures; do NOT drain yet.
        _run_agent_tick_no_drain(job["id"], tmp_path, error="ConnectTimeout: same blip")
        _run_agent_tick_no_drain(job["id"], tmp_path, error="ConnectTimeout: same blip")
        # Healthy run resolves the incident and queues a recovery.
        _run_agent_tick_no_drain(job["id"], tmp_path, final_response="Healthy again")
        # Delayed drain delivers the old alert + recovery + report.
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver):
            sched.drain_delivery_queue(adapters={}, loop=None)
        before_streak2 = len([d for d in deliveries if d[1] and "working again" not in d[0].lower()])
        assert before_streak2 == 1

        # Streak 2: two more identical failures MUST alert on run 2!
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: same blip")
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: same blip")
        after_streak2 = len([d for d in deliveries if d[1] and "working again" not in d[0].lower()])
        assert after_streak2 == 2, f"stale drain resurrected resolved incident: {deliveries!r}"

        # Variant B: streak 3 starts (re-opening incident to detected) BEFORE streak 2's
        # stale alert drains — the stale drain must still not mark the new streak's incident alerted.
        job2 = _make_job(id="h2-reopened-drain", name="reopened drain", failure_alert_after=2)
        cron_jobs.save_jobs([job, job2])
        d2: list[tuple[str, bool]] = []
        _run_agent_tick_no_drain(job2["id"], tmp_path, error="ConnectTimeout: same blip B")
        _run_agent_tick_no_drain(job2["id"], tmp_path, error="ConnectTimeout: same blip B")
        _run_agent_tick_no_drain(job2["id"], tmp_path, final_response="Healthy B")
        # Streak 2 run 1 re-opens the incident row to 'detected' before streak 1's alert drains.
        _run_agent_tick_no_drain(job2["id"], tmp_path, error="ConnectTimeout: same blip B")
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.scheduler._deliver_result", side_effect=lambda jb, c, *a, for_failure=False, **kw: d2.append((c, bool(for_failure)))):
            sched.drain_delivery_queue(adapters={}, loop=None)
        alerts_before = len([x for x in d2 if x[1] and "working again" not in x[0].lower()])
        assert alerts_before == 1
        # Streak 2 run 2 MUST alert!
        _run_agent_tick(job2["id"], tmp_path, d2, error="ConnectTimeout: same blip B")
        alerts_after = len([x for x in d2 if x[1] and "working again" not in x[0].lower()])
        assert alerts_after == 2, f"stale drain poisoned re-opened incident: {d2!r}"


def test_bot_chat_recovery_and_normal_output_use_distinct_delivery_ids(
    monkeypatch, tmp_path, cron_owner,
):
    """HIGH 3: on a Bot Chat job, recovery notice and normal output from the same healthy
    execution must NOT collide on the same downstream Bot Chat delivery_id."""
    from bots import live_delivery as mailbox

    _point_stores(monkeypatch, tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    seen_by_id: dict[str, str] = {}
    delivered: list[tuple[str, str, str]] = []

    def strict_deliver(home, owner, message, *, delivery_id, notification_category="result"):
        if delivery_id in seen_by_id and seen_by_id[delivery_id] != message:
            raise ValueError("delivery id already belongs to a different payload")
        seen_by_id[delivery_id] = message
        delivered.append((delivery_id, notification_category, message))
        return {"status": "settled", "message": message, "delivery_id": delivery_id,
                "notification_category": notification_category}

    monkeypatch.setattr(mailbox, "find_canonical_live_owner", lambda home: {"session_id": "bot-1"})
    monkeypatch.setattr(mailbox, "deliver_to_live_owner", strict_deliver)
    monkeypatch.setattr("gateway.warning_notifications.warning_notifications_enabled", lambda *a, **k: True)

    job = _make_job(
        id="h3-bot-chat", name="bot chat job",
        deliver="bot-chat", failure_alert_after=2,
    )

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        for err in ("ConnectTimeout: blip 1", "ConnectTimeout: blip 2"):
            _run_agent_tick_no_drain(job["id"], tmp_path, error=err)
            with patch("cron.scheduler._hermes_home", tmp_path), \
                 patch("cron.scheduler_delivery._resolve_origin", return_value=None):
                sched.drain_delivery_queue(adapters={}, loop=None)
        assert len(delivered) == 1

        _run_agent_tick_no_drain(job["id"], tmp_path, final_response="Daily report payload")
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None):
            sched.drain_delivery_queue(adapters={}, loop=None)

    assert len(delivered) == 3, f"expected alert + recovery + report, got {delivered!r}"
    rec_and_report = delivered[1:]
    assert rec_and_report[0][0] != rec_and_report[1][0], "recovery and report collided on delivery_id"
    texts = [msg for _, _, msg in rec_and_report]
    assert any("working again" in t.lower() for t in texts)
    assert any("Daily report payload" in t for t in texts)


def test_malformed_pending_recovery_does_not_abort_delivery_queue_drain(
    monkeypatch, tmp_path,
):
    """HIGH 6: an invalid pending_recovery.prior_failures (or other malformed record) must be
    isolated and must never abort drain_delivery_queue for unrelated queued deliveries."""
    _point_stores(monkeypatch, tmp_path)
    bad_job = _make_job(
        id="h6-bad", name="corrupt pending",
        failure_alert_after=2,
        failure_alert_state={
            "pending_recovery": {"streak_id": "s-bad", "prior_failures": "not-an-int"},
        },
    )
    good_job = _make_job(id="h6-good", name="unrelated job")
    sent: list[tuple[str, str]] = []

    def fake_deliver(jb, content, adapters=None, loop=None, *, for_failure=False):
        sent.append((jb["id"], content))

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([bad_job, good_job])
        delivery_queue.enqueue("exec-good-1", dict(good_job), "Unrelated report", for_failure=False)

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver):
            drained = sched.drain_delivery_queue(adapters={}, loop=None)

    assert drained >= 1
    assert any(jid == "h6-good" and "Unrelated report" in text for jid, text in sent)


def test_flush_pending_recoveries_revalidates_deleted_edited_and_destination_under_fence(
    monkeypatch, tmp_path,
):
    """MED 14: flush_pending_recoveries must revalidate job existence, threshold (>1), and
    current destination under the job fence rather than acting on a stale snapshot."""
    from cron.failure_alert_threshold import flush_pending_recoveries

    _point_stores(monkeypatch, tmp_path)
    j_del = _make_job(
        id="m14-del", name="deleted job", failure_alert_after=2,
        failure_alert_state={"pending_recovery": {"streak_id": "s-del", "prior_failures": 2}},
    )
    j_n1 = _make_job(
        id="m14-n1", name="edited to n1", failure_alert_after=2,
        failure_alert_state={"pending_recovery": {"streak_id": "s-n1", "prior_failures": 2}},
    )
    j_dest = _make_job(
        id="m14-dest", name="edited dest", deliver="slack:old", failure_alert_after=2,
        failure_alert_state={"pending_recovery": {"streak_id": "s-dest", "prior_failures": 2}},
    )

    real_load_jobs = cron_jobs.load_jobs
    mutated = {"done": False}

    def stale_snapshot_then_mutate():
        # Return the pre-mutation snapshot on the initial scan, then mutate the real store
        # BEFORE per-job processing runs (simulating concurrent delete/edit).
        snap = real_load_jobs()
        if not mutated["done"]:
            mutated["done"] = True
            cron_jobs.remove_job("m14-del")
            updated = [
                dict(j_n1, failure_alert_after=1),
                dict(j_dest, deliver="slack:new-ops"),
            ]
            cron_jobs.save_jobs(updated)
        return snap

    enqueued: list[tuple[str, str]] = []
    real_enqueue = delivery_queue.enqueue

    def spy_enqueue(key, jb, content, *, for_failure=False):
        enqueued.append((jb["id"], jb.get("deliver")))
        return real_enqueue(key, jb, content, for_failure=for_failure)

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([j_del, j_n1, j_dest])
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.jobs.load_jobs", side_effect=stale_snapshot_then_mutate), \
             patch("cron.delivery_queue.enqueue", side_effect=spy_enqueue):
            flush_pending_recoveries()

        assert enqueued == [("m14-dest", "slack:new-ops")], (
            f"expected only m14-dest with fresh destination, got {enqueued!r}"
        )
        # m14-n1's pending_recovery must be cleared without sending.
        assert "failure_alert_state" not in (cron_jobs.get_job("m14-n1") or {})
        assert "failure_alert_state" not in (cron_jobs.get_job("m14-dest") or {})


# ── Review round 4: MED 7, 8, 9, 10, 11, 12 ───────────────────────────────


def test_receipt_replay_after_failure_enqueue_and_drain_reconciles_alert_queued(
    monkeypatch, tmp_path,
):
    """MED 7: if a crash happens after failure alert enqueue+drain but before mark_job_run,
    receipt replay sees incident_acked=True (cooldown active) yet MUST still reconcile from
    the execution's existing delivery_queue row and persist alert_queued=True."""
    from cron.scheduler_bookkeeping import finish_completed_run

    _point_stores(monkeypatch, tmp_path)
    job = _make_job(
        id="med7-replay", name="replay alert", failure_alert_after=2, failure_streak=1,
        failure_alert_state={"streak_id": "s-m7", "scheduled_failures": 1, "alert_queued": False},
    )
    exec_id = "exec-med7-crash"
    err = "ConnectTimeout: blip 2"

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        # Simulate pre-crash enqueue + drain (marks incident alerted, queue row delivered),
        # WITHOUT mark_job_run having run yet.
        acked, inc_id = sched._upsert_incident_for_failure(job, err)
        assert acked is False and inc_id
        incidents.set_incident_state(inc_id, "alerted")
        delivery_queue.enqueue(exec_id, dict(job, execution_id=exec_id), "alert text", for_failure=True)
        delivery_queue.drain(lambda *a: None)

        # Now replay the receipt for exec_id.
        replayed_job = dict(cron_jobs.get_job(job["id"]), execution_id=exec_id)
        d = sched._RunDelivery(replayed_job, False, err)
        fence = sched._FireOwnership(dict(replayed_job, fire_claim=None))
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None):
            sched._save_compose_deliver(
                d, fence, "", "out", adapters=None, loop=None, verbose=False, execution_token=None,
            )
            assert d.incident_acked is True
            finish_completed_run(d, None, exec_id, recovered=True)

        stored = cron_jobs.get_job(job["id"])
        assert (stored.get("failure_alert_state") or {}).get("alert_queued") is True


def test_external_worker_handoff_and_unknown_outcome_persist_alert_queued(
    monkeypatch, tmp_path,
):
    """MED 8: both pre-handoff dispatch failure (scheduler.py) and record_unknown_worker_outcome
    (scheduler_worker_failure.py) must pass failure_alert_queued into mark_job_run."""
    from cron.executions import create_execution, give_up_execution
    from cron.scheduler_worker_failure import record_unknown_worker_outcome

    _point_stores(monkeypatch, tmp_path)

    # Path A: pre-handoff dispatch failure
    job_a = _make_job(
        id="med8-handoff", name="handoff fail", failure_alert_after=2, failure_streak=1,
        failure_alert_state={"streak_id": "s-h8", "scheduled_failures": 1, "alert_queued": False},
    )
    # Path B: unknown worker outcome
    job_b = _make_job(
        id="med8-unknown", name="worker death", failure_alert_after=2, failure_streak=1,
        failure_alert_state={"streak_id": "s-u8", "scheduled_failures": 1, "alert_queued": False},
    )

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job_a, job_b])
        claimed_a = cron_jobs.claim_job_for_fire(job_a["id"], return_job=True)
        claimed_b = cron_jobs.claim_job_for_fire(job_b["id"], return_job=True)
        exec_b = create_execution(job_b["id"], source="ticker")["id"]
        give_up_execution(exec_b, reason="worker died")
        claimed_b["execution_id"] = exec_b

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.scheduler._launch_external_cron_worker", side_effect=RuntimeError("spawn failed")), \
             patch("cron.scheduler._deliver_result", return_value=None):
            sched.run_one_job(dict(claimed_a))
            record_unknown_worker_outcome(dict(claimed_b))

        stored_a = cron_jobs.get_job(job_a["id"])
        stored_b = cron_jobs.get_job(job_b["id"])
        assert (stored_a.get("failure_alert_state") or {}).get("alert_queued") is True
        assert (stored_b.get("failure_alert_state") or {}).get("alert_queued") is True


def test_receipt_replay_restores_scheduled_instant_so_retry_rerun_does_not_advance_count(
    monkeypatch, tmp_path,
):
    """MED 9: reconcile_pending must restore _scheduled_instant from the execution ledger so
    a replayed retry_unreachable re-run is recognized by is_retry_run and does NOT increment
    scheduled_failures or alert early."""
    import json
    from cron.executions import create_execution, give_up_execution
    from cron.scheduler_authority import journal_path, reconcile_pending

    _point_stores(monkeypatch, tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    retry_at = "2026-12-13T19:05:00+00:00"
    job = _make_job(
        id="med9-retry-replay", name="retry replay", failure_alert_after=2, failure_streak=1,
        failure_alert_state={"streak_id": "s-m9", "scheduled_failures": 1, "alert_queued": False},
        unreachable_retry={"attempt": 1, "at": retry_at, "expr": "*/5 * * * *", "cause": "model_unreachable"},
    )
    deliveries: list[tuple[str, bool]] = []

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        row = create_execution(job["id"], source="ticker", scheduled_instant=retry_at)
        exec_id = row["id"]
        give_up_execution(exec_id, reason="firer died before bookkeeping")
        # Write a refusal admission journal (no live owner needed; uses stored job without _scheduled_instant).
        jpath = journal_path(job["id"], exec_id)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps({
            "params": {"job_id": job["id"], "request_id": exec_id},
            "job": dict(job),  # deliberately lacks _scheduled_instant (matches stored job)
            "refusal": [False, "out", "", "ConnectTimeout: retry failed"],
        }), encoding="utf-8")

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.scheduler._deliver_result",
                   side_effect=lambda jb, c, *a, for_failure=False, **kw: deliveries.append((c, bool(for_failure)))):
            reconcile_pending(allow_connect=False)
            sched.drain_delivery_queue(adapters={}, loop=None)

        assert not jpath.exists(), "receipt journal was not replayed"
        stored = cron_jobs.get_job(job["id"])
        assert stored["failure_streak"] == 2
        assert (stored.get("failure_alert_state") or {}).get("scheduled_failures") == 1, (
            f"replayed retry_unreachable run must not advance scheduled_failures: {stored!r}"
        )
        assert deliveries == [], f"replayed retry_unreachable must not alert early: {deliveries!r}"


def test_manual_extra_fire_does_not_count_toward_threshold(monkeypatch, tmp_path):
    """MED 10: a manual extra fire (extra_fire.is_extra(job)) must NOT advance
    scheduled_failures or trigger a threshold alert in either prediction or persistence."""
    from cron.failure_alert_threshold import scheduled_failure_count, should_withhold_failure_alert

    _point_stores(monkeypatch, tmp_path)
    job = _make_job(
        id="med10-manual", name="manual fire", failure_alert_after=2, failure_streak=1,
        next_run_at="2099-01-01T00:00:00+00:00",
        failure_alert_state={"streak_id": "s-m10", "scheduled_failures": 1, "alert_queued": False},
    )
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        claimed = cron_jobs.claim_job_for_fire(job["id"], manual=True, return_job=True)
        assert isinstance(claimed, dict)
        from cron import extra_fire
        assert extra_fire.is_extra(claimed) is True
        assert scheduled_failure_count(claimed) == 1
        assert should_withhold_failure_alert(claimed, "ConnectTimeout: manual blip") is True

        cron_jobs.mark_job_run(job["id"], False, "ConnectTimeout: manual blip")
        stored = cron_jobs.get_job(job["id"])
        assert stored["failure_streak"] == 2
        assert (stored.get("failure_alert_state") or {}).get("scheduled_failures") == 1


def test_unrunnable_auto_paused_jobs_alert_immediately_despite_threshold(monkeypatch, tmp_path):
    """MED 11: missing-script (no_agent) and empty-payload jobs auto-pause on first failure;
    their only alert must NOT be withheld by failure_alert_after > 1."""
    from cron.failure_alert_threshold import immediate_failure_class, should_withhold_failure_alert
    from cron.jobs import EMPTY_PAYLOAD_ERROR
    from cron.jobs_invariants import NO_AGENT_WITHOUT_SCRIPT_ERROR

    job_no_script = _make_job(id="med11-noscript", no_agent=True, script=None, failure_alert_after=3)
    job_empty = _make_job(id="med11-empty", prompt="", failure_alert_after=3)

    assert immediate_failure_class(job_no_script, NO_AGENT_WITHOUT_SCRIPT_ERROR) == "unrunnable_auto_paused"
    assert should_withhold_failure_alert(job_no_script, NO_AGENT_WITHOUT_SCRIPT_ERROR) is False
    assert immediate_failure_class(job_empty, EMPTY_PAYLOAD_ERROR) == "unrunnable_auto_paused"
    assert should_withhold_failure_alert(job_empty, EMPTY_PAYLOAD_ERROR) is False


@pytest.mark.parametrize("error_text,expected_immediate", [
    ("HTTP Error 401: Unauthorized", True),
    ("HTTP/1.1 401 Unauthorized", True),
    ("API key expired", True),
    ("API key revoked", True),
    ("HTTP/1.1 401: Authentication Error, All connection attempts failed", False),
    ("HTTP 403 Forbidden", False),
    ("unauthorized", False),
])
def test_http_401_variants_and_expired_revoked_api_key_classify_immediately(
    error_text, expected_immediate,
):
    """MED 12: HTTP Error 401, HTTP/1.1 401, API key expired/revoked must alert immediately,
    while connect-flavored 401 proxy refusals and bare 403/unauthorized remain gated."""
    from cron.failure_alert_threshold import immediate_failure_class

    job = _make_job(id="med12-401", failure_alert_after=3)
    result = immediate_failure_class(job, error_text)
    if expected_immediate:
        assert result == "auth", f"expected immediate 'auth' for {error_text!r}, got {result!r}"
    else:
        assert result is None, f"expected transient/None for {error_text!r}, got {result!r}"



