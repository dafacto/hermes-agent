"""Behaviour contracts for per-job and global ``failure_alert_after`` thresholds.

Covers:
- Blip then success: silent delivery while recording the run and incident.
- N consecutive failures: exactly one alert at the Nth failure (plus cooldown after).
- Non-transient errors on run 1 with N=3: immediate alert (blocked_config, auth, etc.).
- Recovery ("working again") notice: sent only after a failure notice was actually delivered
  for that streak, never after a withheld streak or failed delivery, and never for jobs that
  did not opt in.
- Default unchanged: absent (or 1) behaves byte-for-byte identically to pre-feature behaviour.
- Persistence across gateway restarts: ``failure_streak`` and ``failure_alert_sent`` survive
  store reload and reset cleanly on recovery.
- CLI: ``hermes cron edit`` sets and clears ``failure_alert_after``; ``hermes cron list``
  displays it; invalid values are rejected.
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from cron import delivery_queue, incidents
import cron.jobs as cron_jobs
import cron.scheduler as sched
from hermes_cli.cron import cron_command
from hermes_cli.subcommands.cron import build_cron_parser


def _point_stores(monkeypatch, tmp_path):
    monkeypatch.setattr(incidents, "EXECUTIONS_FILE", tmp_path / "cron" / "executions.db")
    monkeypatch.setattr(delivery_queue, "DELIVERY_DB", tmp_path / "cron" / "deliveries.db")
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
    )
    return incidents


def _make_job(**overrides):
    job = {
        "id": "flap-test-job",
        "name": "nightly sync",
        "prompt": "Run the nightly sync check.",
        "enabled": True,
        "state": "scheduled",
        "schedule": {"kind": "interval", "minutes": 5, "display": "every 5m"},
        "deliver": "slack:alerts",
        "model": "test-model",
        "provider": None,
        "provider_snapshot": "openrouter",
        "base_url": None,
        "failure_streak": 0,
    }
    job.update(overrides)
    return job


def _run_agent_tick(
    job_id: str,
    tmp_path: Path,
    deliveries: list[tuple[str, bool]],
    *,
    error: str | None = None,
    final_response: str = "[SILENT]",
    delivery_fails: bool = False,
) -> None:
    """Run one real scheduler tick against the persisted job in ``tmp_path``, then drain the
    durable delivery queue so alert/recovery deliveries go through the real drain hook."""
    stored = cron_jobs.get_job(job_id)
    assert stored is not None

    def fake_deliver_result(jb, content, adapters=None, loop=None, *, for_failure=False):
        if delivery_fails:
            return "adapter unavailable"
        deliveries.append((content, bool(for_failure)))
        return None

    mcp_target = (
        "tools.mcp.discovery.discover_mcp_tools"
        if importlib.util.find_spec("tools.mcp.discovery") is not None
        else "tools.mcp.manager.discover_mcp_tools"
    )
    with cron_jobs.use_cron_store(tmp_path), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch(mcp_target, return_value=[]), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider",
               return_value={
                   "api_key": "test-key",
                   "base_url": "https://example.invalid/v1",
                   "provider": "openrouter",
                   "api_mode": "chat_completions",
               }), \
         patch("cron.scheduler._deliver_result", side_effect=fake_deliver_result), \
         patch("run_agent.AIAgent") as mock_agent_cls:
        mock_agent = MagicMock()
        if error is not None:
            mock_agent.run_conversation.side_effect = RuntimeError(error)
        else:
            mock_agent.run_conversation.return_value = {"final_response": final_response}
        mock_agent_cls.return_value = mock_agent
        sched.run_one_job(dict(stored))
        sched.drain_delivery_queue(adapters={}, loop=None)


# ── Core threshold behaviour ───────────────────────────────────────────────


def test_blip_then_success_is_silent_with_incident_recorded(monkeypatch, tmp_path, cron_owner):
    """A single transient blip under N=3 stays silent, still records the incident and streak,
    and healing on the next run sends nothing."""
    inc = _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(failure_alert_after=3)

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _run_agent_tick(
            job["id"], tmp_path, deliveries,
            error="Incomplete upstream response: relay failure gaierror",
        )
        assert deliveries == [], "single blip under N=3 must not deliver an alert"
        stored = cron_jobs.get_job(job["id"])
        assert stored["failure_streak"] == 1
        assert stored["last_status"] == "error"
        assert stored.get("last_failure") is not None
        assert not (stored.get("failure_alert_state") or {}).get("alert_queued")
        rows = inc.list_incidents()
        assert len(rows) == 1
        assert rows[0]["state"] == "detected"

        # Next run succeeds silently -> no recovery notice because no alert was ever delivered.
        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert deliveries == [], "healing after a withheld streak must send nothing"
        healed = cron_jobs.get_job(job["id"])
        assert healed["failure_streak"] == 0
        assert healed["last_status"] == "ok"
        assert inc.get_incident(rows[0]["id"])["state"] == "resolved"


def test_n_consecutive_failures_deliver_exactly_one_alert_at_nth(monkeypatch, tmp_path, cron_owner):
    """With N=3, runs 1 and 2 are withheld, run 3 delivers exactly one alert, and run 4 is
    held by the incident cooldown."""
    inc = _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(failure_alert_after=3)
    transient_err = "ConnectTimeout: timed out connecting to upstream endpoint"

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])

        _run_agent_tick(job["id"], tmp_path, deliveries, error=transient_err)
        assert len(deliveries) == 0
        assert cron_jobs.get_job(job["id"])["failure_streak"] == 1

        _run_agent_tick(job["id"], tmp_path, deliveries, error=transient_err)
        assert len(deliveries) == 0
        assert cron_jobs.get_job(job["id"])["failure_streak"] == 2

        _run_agent_tick(job["id"], tmp_path, deliveries, error=transient_err)
        assert len(deliveries) == 1, "must alert on the Nth consecutive failure"
        assert deliveries[0][1] is True
        stored = cron_jobs.get_job(job["id"])
        assert stored["failure_streak"] == 3
        assert (stored.get("failure_alert_state") or {}).get("alert_queued") is True
        rows = inc.list_incidents()
        assert len(rows) == 1 and rows[0]["state"] == "alerted"

        # 4th failure with the same signature stays quiet inside the reminder cooldown.
        _run_agent_tick(job["id"], tmp_path, deliveries, error=transient_err)
        assert len(deliveries) == 1
        assert cron_jobs.get_job(job["id"])["failure_streak"] == 4


def test_global_config_default_applies_and_per_job_overrides(monkeypatch, tmp_path, cron_owner):
    """``cron.failure_alert_after`` in config.yaml applies when a job omits the setting, and an
    explicit per-job ``failure_alert_after: 1`` overrides it back to immediate alerts."""
    _point_stores(monkeypatch, tmp_path)
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
        "cron:\n  failure_alert_after: 3\n"
    )
    deliveries: list[tuple[str, bool]] = []
    inherited = _make_job(id="inherit-global", name="inherit global")
    opted_out = _make_job(id="explicit-one", name="explicit one", failure_alert_after=1)

    with cron_jobs.use_cron_store(tmp_path), \
         monkeypatch.context() as mp:
        mp.setenv("HERMES_HOME", str(tmp_path))
        cron_jobs.save_jobs([inherited, opted_out])

        _run_agent_tick(inherited["id"], tmp_path, deliveries, error="ConnectTimeout: blip")
        assert deliveries == [], "global cron.failure_alert_after=3 must withhold run 1"

        _run_agent_tick(opted_out["id"], tmp_path, deliveries, error="ConnectTimeout: blip")
        assert len(deliveries) == 1, "per-job failure_alert_after=1 must override global default"


# ── Non-transient immediate alerts ─────────────────────────────────────────


@pytest.mark.parametrize("error_text", [
    "HTTP 401 Unauthorized: invalid API key",
    "AuthError: No credentials stored for provider openrouter",
    "Error code: 402 - insufficient credits",
    "HTTP 404: model_not_found",
])
def test_non_transient_error_on_run_1_alerts_immediately(
    monkeypatch, tmp_path, cron_owner, error_text,
):
    """Auth/credential, billing, and model-not-found errors alert on run 1 even with N=3."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(failure_alert_after=3)

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _run_agent_tick(job["id"], tmp_path, deliveries, error=error_text)
        assert len(deliveries) == 1, f"non-transient error must alert on run 1: {error_text}"
        assert (cron_jobs.get_job(job["id"]).get("failure_alert_state") or {}).get("alert_queued") is True


def test_blocked_config_on_run_1_alerts_immediately(monkeypatch, tmp_path, cron_owner):
    """[blocked_config] preflight errors always alert immediately even with N=3."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(failure_alert_after=3)

    def fake_run_job(_job, **_kw):
        return (False, "blocked", "", "[blocked_config] provider credential missing")

    def fake_deliver_result(jb, content, adapters=None, loop=None, *, for_failure=False):
        deliveries.append((content, bool(for_failure)))

    with cron_jobs.use_cron_store(tmp_path), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("cron.scheduler.run_job", side_effect=fake_run_job), \
         patch("cron.scheduler._deliver_result", side_effect=fake_deliver_result):
        cron_jobs.save_jobs([job])
        sched.run_one_job(dict(job))
        sched.drain_delivery_queue(adapters={}, loop=None)

        assert len(deliveries) == 1
        assert "did not run" in deliveries[0][0]
        assert (cron_jobs.get_job(job["id"]).get("failure_alert_state") or {}).get("alert_queued") is True


def test_script_timeout_with_auth_in_filename_is_still_withheld(monkeypatch, tmp_path):
    """A script timeout whose path contains 'auth' must not be misclassified as an auth error."""
    from cron.failure_alert_threshold import should_withhold_failure_alert

    job = _make_job(failure_alert_after=3, no_agent=True, failure_streak=0)
    err = "Script timed out after 3600s: /home/user/.hermes/scripts/check_auth_health.py"
    assert should_withhold_failure_alert(job, err) is True


# ── Recovery notice gating ─────────────────────────────────────────────────


def test_recovery_notice_only_after_queued_alert(monkeypatch, tmp_path, cron_owner):
    """Recovery notice fires iff a failure alert was queued/handed to delivery in this streak
    (even on a [SILENT] green run, and even if the alert's delivery later failed), and clears
    on the next green run."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(failure_alert_after=2)

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        # Fail twice -> alert queued on run 2.
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 1")
        assert len(deliveries) == 0
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 2")
        assert len(deliveries) == 1
        assert (cron_jobs.get_job(job["id"]).get("failure_alert_state") or {}).get("alert_queued") is True

        # Recover on run 3 with [SILENT] -> sends exactly one recovery notice on failure lane.
        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 2
        recovery_text, for_failure = deliveries[1]
        assert for_failure is True
        assert "working again" in recovery_text.lower()
        assert cron_jobs.get_job(job["id"])["failure_streak"] == 0
        assert "failure_alert_state" not in cron_jobs.get_job(job["id"])

        # Subsequent silent green run -> nothing delivered.
        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 2

        # Under the queue-based rule: if the Nth alert was queued, recovery still fires on
        # healing even if the alert's delivery later failed (accepted trade-off).
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 3")
        _run_agent_tick(
            job["id"], tmp_path, deliveries,
            error="ConnectTimeout: blip 4", delivery_fails=True,
        )
        assert (cron_jobs.get_job(job["id"]).get("failure_alert_state") or {}).get("alert_queued") is True
        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 3
        assert deliveries[2][1] is True and "working again" in deliveries[2][0].lower()


# ── Default behaviour unchanged ────────────────────────────────────────────


def test_default_absent_threshold_behaves_identically_to_today(monkeypatch, tmp_path, cron_owner):
    """When failure_alert_after is absent (default), run 1 alerts immediately and subsequent
    green runs deliver exact normal output (or silence on [SILENT]) with no recovery notice."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job()  # no failure_alert_after key

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip")
        assert len(deliveries) == 1, "default must alert on first failure"

        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 1, "default must not add a recovery notice on [SILENT]"

        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 2")
        assert len(deliveries) == 2

        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="All checks green")
        assert len(deliveries) == 3
        assert deliveries[2] == ("All checks green", False)


# ── Restart persistence & streak reset ─────────────────────────────────────


def test_streak_and_alert_flag_persist_and_reset_across_restart(monkeypatch, tmp_path, cron_owner):
    """failure_streak and failure_alert_sent persist in jobs.json across a simulated gateway
    restart and reset cleanly on recovery."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(failure_alert_after=3)

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])

        # Fail 1 -> reload from disk (simulated restart) -> fail 2 (still withheld) -> succeed.
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip")
        reloaded = cron_jobs.load_jobs()[0]
        assert reloaded["failure_streak"] == 1
        assert not (reloaded.get("failure_alert_state") or {}).get("alert_queued")

        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip")
        reloaded = cron_jobs.load_jobs()[0]
        assert reloaded["failure_streak"] == 2
        assert deliveries == []

        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        reloaded = cron_jobs.load_jobs()[0]
        assert reloaded["failure_streak"] == 0
        assert deliveries == []

        # After reset, a new single failure is streak 1 again (withheld, not streak 3).
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip")
        assert deliveries == []
        assert cron_jobs.load_jobs()[0]["failure_streak"] == 1

        # Push to streak 3 -> alert delivered and flag persisted across reload -> recovery fires.
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip")
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip")
        assert len(deliveries) == 1
        reloaded = cron_jobs.load_jobs()[0]
        assert reloaded["failure_streak"] == 3
        assert (reloaded.get("failure_alert_state") or {}).get("alert_queued") is True

        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 2
        assert "working again" in deliveries[1][0].lower()
        reloaded = cron_jobs.load_jobs()[0]
        assert reloaded["failure_streak"] == 0
        assert "failure_alert_state" not in reloaded


# ── CLI: cron edit & cron list ─────────────────────────────────────────────


def test_cli_edit_sets_and_clears_and_list_shows_failure_alert_after(tmp_path, monkeypatch, capsys):
    """``hermes cron edit --failure-alert-after`` sets and clears the setting, rejects invalid
    values, and ``hermes cron list`` renders it when set."""
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")

    job = cron_jobs.create_job(prompt="Check health", schedule="every 10m", name="health probe")
    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")
    build_cron_parser(subparsers, cmd_cron=cron_command)

    # Set to 3.
    args = parser.parse_args(["cron", "edit", job["id"], "--failure-alert-after", "3"])
    assert cron_command(args) == 0
    assert cron_jobs.get_job(job["id"])["failure_alert_after"] == 3
    capsys.readouterr()

    # Shown in cron list.
    list_args = parser.parse_args(["cron", "list"])
    assert cron_command(list_args) == 0
    list_out = capsys.readouterr().out
    assert "3 consecutive failures" in list_out

    # Invalid value rejected cleanly.
    bad_args = parser.parse_args(["cron", "edit", job["id"], "--failure-alert-after", "0"])
    assert cron_command(bad_args) == 1
    assert cron_jobs.get_job(job["id"])["failure_alert_after"] == 3
    capsys.readouterr()

    # Clear with empty string -> key removed and hidden in cron list.
    clear_args = parser.parse_args(["cron", "edit", job["id"], "--failure-alert-after", ""])
    assert cron_command(clear_args) == 0
    assert "failure_alert_after" not in cron_jobs.get_job(job["id"])
    capsys.readouterr()

    assert cron_command(list_args) == 0
    list_out_after = capsys.readouterr().out
    assert "consecutive failures" not in list_out_after

    # `cron create --failure-alert-after` persists on creation.
    create_args = parser.parse_args([
        "cron", "create", "every 15m", "Check queue", "--name", "queue probe",
        "--failure-alert-after", "4",
    ])
    assert cron_command(create_args) == 0
    created = next(j for j in cron_jobs.load_jobs() if j["name"] == "queue probe")
    assert created["failure_alert_after"] == 4


def test_no_agent_direct_delivery_threshold_and_queued_recovery(monkeypatch, tmp_path, cron_owner):
    """no_agent script jobs deliver failure alerts directly, while recovery notices go through
    delivery_queue (idempotent across concurrent flushes/restarts)."""
    inc = _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(
        id="script-flap", name="script probe", no_agent=True,
        script="probe.sh", failure_alert_after=2,
    )
    outcomes = [
        (False, "out", "", "Script exited with code 1: connect timed out"),
        (False, "out", "", "Script exited with code 1: connect timed out"),
        (True, "out", sched.SILENT_MARKER, None),
    ]

    def fake_deliver_result(jb, content, adapters=None, loop=None, *, for_failure=False):
        deliveries.append((content, bool(for_failure)))

    with cron_jobs.use_cron_store(tmp_path), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("cron.scheduler._deliver_result", side_effect=fake_deliver_result):
        cron_jobs.save_jobs([job])
        for outcome in outcomes:
            stored = cron_jobs.get_job(job["id"])
            with patch("cron.scheduler.run_job", return_value=outcome):
                sched.run_one_job(dict(stored))

        # Before drain: only the direct failure alert was delivered; recovery is queued.
        assert len(deliveries) == 1
        assert deliveries[0][1] is True and "failed" in deliveries[0][0].lower()
        assert sched.drain_delivery_queue(adapters={}, loop=None) == 1
        assert len(deliveries) == 2
        assert deliveries[1][1] is True and "working again" in deliveries[1][0].lower()
        final_job = cron_jobs.get_job(job["id"])
        assert final_job["failure_streak"] == 0
        assert "failure_alert_state" not in final_job
        assert inc.list_incidents()[0]["state"] == "resolved"


def test_recovery_notice_coexists_with_non_silent_output_and_failure_deliver(
    monkeypatch, tmp_path, cron_owner,
):
    """When an alerted job recovers with non-silent output, both normal output (deliver lane)
    and recovery notice (failure_deliver lane) are delivered without colliding in the queue."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(
        id="dual-lane", name="dual lane job",
        deliver="slack:reports", failure_deliver="slack:alerts",
        failure_alert_after=2,
    )

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 1")
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 2")
        assert len(deliveries) == 1

        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="Weekly digest ready")
        assert len(deliveries) == 3
        by_lane = {(for_failure, "working again" in text.lower()): text for text, for_failure in deliveries[1:]}
        assert by_lane[(False, False)] == "Weekly digest ready"
        assert "working again" in by_lane[(True, True)].lower()
        assert cron_jobs.get_job(job["id"])["last_status"] == "ok"


def test_crash_failure_path_honours_threshold_and_arms_recovery(monkeypatch, tmp_path, cron_owner):
    """Exceptions escaping run_job go through _deliver_crash_failure and must obey the same
    threshold and recovery tracking."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(id="crash-flap", name="crash probe", failure_alert_after=2)

    def fake_deliver_result(jb, content, adapters=None, loop=None, *, for_failure=False):
        deliveries.append((content, bool(for_failure)))

    with cron_jobs.use_cron_store(tmp_path), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("cron.scheduler._deliver_result", side_effect=fake_deliver_result):
        cron_jobs.save_jobs([job])

        for _ in range(2):
            stored = cron_jobs.get_job(job["id"])
            with patch("cron.scheduler.run_job", side_effect=RuntimeError("ConnectTimeout: crash")):
                sched.run_one_job(dict(stored))

        assert len(deliveries) == 1, "crash 1 withheld, crash 2 alerted"
        assert (cron_jobs.get_job(job["id"]).get("failure_alert_state") or {}).get("alert_queued") is True


def test_normalization_and_doctor_validation():
    """Validation rejects bools, <= 0, non-integers; tolerant reads and cron doctor handle
    corrupt hand-edited values safely."""
    from cron.failure_alert_threshold import (
        normalize_failure_alert_after, resolve_failure_alert_after, reset_warning_state,
    )
    from hermes_cli.cron import _cron_doctor_issues_for_job

    assert normalize_failure_alert_after(None) is None
    assert normalize_failure_alert_after("") is None
    assert normalize_failure_alert_after("   ") is None
    assert normalize_failure_alert_after("3") == 3
    assert normalize_failure_alert_after(1) == 1
    for bad in (True, False, 0, -2, 1.5, "abc", "0"):
        with pytest.raises(ValueError):
            normalize_failure_alert_after(bad)

    reset_warning_state()
    corrupt_job = _make_job(failure_alert_after="not-a-number")
    assert resolve_failure_alert_after(corrupt_job) == 1
    issues = _cron_doctor_issues_for_job(corrupt_job)
    assert any("failure_alert_after" in issue for issue in issues)


# ── Review round 1: transient vs real auth errors (MEDIUM 1) ───────────────


@pytest.mark.parametrize("error_text", [
    "AuthError: token refresh failed: Connection timed out",
    "HTTP 403 Forbidden",
    "Script exited with code 1: HTTP 403 Forbidden (CDN challenge)",
    "RuntimeError: unauthorized",
])
def test_transient_auth_and_bare_403_unauthorized_are_withheld(error_text):
    """Retryable/network AuthError text, bare 403 Forbidden, and bare 'unauthorized' without a
    credential hint must be withheld under N=3 rather than alerting immediately."""
    from cron.failure_alert_threshold import should_withhold_failure_alert

    job = _make_job(failure_alert_after=3, failure_streak=0)
    assert should_withhold_failure_alert(job, error_text) is True, error_text
    script_job = _make_job(failure_alert_after=3, no_agent=True, failure_streak=0)
    assert should_withhold_failure_alert(script_job, error_text) is True, error_text


def test_structured_auth_error_retryable_vs_credential_failure(monkeypatch, tmp_path, cron_owner):
    """Structured AuthError.retryable / transient refresh codes are withheld under N=3, whereas
    a non-retryable credential AuthError alerts immediately on run 1."""
    from hermes_cli.auth_constants import AuthError

    _point_stores(monkeypatch, tmp_path)
    transient_exceptions = [
        # Nous Portal 5xx (auth_nous.py:794)
        AuthError(
            "Nous Portal is temporarily unavailable (HTTP 503).",
            provider="nous", code="temporarily_unavailable", retryable=True,
        ),
        # Nous Portal edge firewall challenge (auth_nous.py:805)
        AuthError(
            "Nous Portal's edge firewall challenged the token refresh (HTTP 403, "
            "x-vercel-mitigated=deny). Credentials kept; try again shortly.",
            provider="nous", code="upstream_blocked", retryable=True,
        ),
        # Qwen OAuth refresh network failure (auth_qwen.py:76)
        AuthError(
            "Qwen OAuth refresh failed: Connection timed out",
            provider="qwen", code="qwen_refresh_unreachable",
        ),
    ]

    for idx, exc in enumerate(transient_exceptions):
        deliveries: list[tuple[str, bool]] = []
        job = _make_job(id=f"transient-auth-{idx}", name=f"transient auth {idx}", failure_alert_after=3)
        with cron_jobs.use_cron_store(tmp_path):
            cron_jobs.save_jobs([job])
            stored = cron_jobs.get_job(job["id"])

            def fake_deliver_result(jb, content, adapters=None, loop=None, *, for_failure=False):
                deliveries.append((content, bool(for_failure)))

            mcp_target = (
                "tools.mcp.discovery.discover_mcp_tools"
                if importlib.util.find_spec("tools.mcp.discovery") is not None
                else "tools.mcp.manager.discover_mcp_tools"
            )
            with patch("cron.scheduler._hermes_home", tmp_path), \
                 patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
                 patch("hermes_cli.env_loader.load_hermes_dotenv"), \
                 patch("hermes_cli.env_loader.reset_secret_source_cache"), \
                 patch(mcp_target, return_value=[]), \
                 patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=exc), \
                 patch("cron.scheduler._deliver_result", side_effect=fake_deliver_result):
                sched.run_one_job(dict(stored))
                sched.drain_delivery_queue(adapters={}, loop=None)

            assert deliveries == [], f"transient AuthError must be withheld: {exc!r}"

    # Real non-retryable credential AuthError alerts immediately on run 1 even with
    # preflight disabled and an opaque message lacking text keywords.
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
        "cron:\n  preflight: false\n"
    )
    real_exc = AuthError(
        "Grant rejected by token endpoint.",
        provider="nous", code="invalid_grant", relogin_required=False, retryable=False,
    )
    deliveries = []
    job = _make_job(id="real-auth-err", name="real auth err", failure_alert_after=3)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        stored = cron_jobs.get_job(job["id"])

        def fake_deliver_result(jb, content, adapters=None, loop=None, *, for_failure=False):
            deliveries.append((content, bool(for_failure)))

        mcp_target = (
            "tools.mcp.discovery.discover_mcp_tools"
            if importlib.util.find_spec("tools.mcp.discovery") is not None
            else "tools.mcp.manager.discover_mcp_tools"
        )
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch(mcp_target, return_value=[]), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=real_exc), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver_result):
            sched.run_one_job(dict(stored))
            sched.drain_delivery_queue(adapters={}, loop=None)

        assert len(deliveries) == 1, "real credential AuthError must alert immediately on run 1"


# ── Review round 1: retry_unreachable re-runs excluded from N (MEDIUM 2) ───


def test_retry_unreachable_reruns_do_not_count_toward_threshold(monkeypatch, tmp_path, cron_owner):
    """Automatic retry_unreachable re-runs increment failure_streak (preserving review-nudge
    semantics) but must NOT count toward failure_alert_after=N: one unreachable episode (1
    scheduled run + 3 ladder re-runs) counts as 1 scheduled failure, not 4."""
    from cron.occurrences import scheduled_instant
    from cron.unreachable_retry import STATE_KEY

    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(
        id="retry-ladder-flap",
        name="retry ladder job",
        schedule={"kind": "interval", "minutes": 180, "display": "every 180m"},
        failure_alert_after=3,
    )

    class _ConnectError(Exception):
        pass

    _ConnectError.__name__ = "ConnectError"

    def _run_once(stored_job: dict, *, exc: Exception, is_ladder_rung: bool) -> None:
        snap = dict(stored_job)
        if is_ladder_rung:
            snap["_scheduled_instant"] = scheduled_instant(snap[STATE_KEY]["at"])

        def fake_deliver_result(jb, content, adapters=None, loop=None, *, for_failure=False):
            deliveries.append((content, bool(for_failure)))

        mcp_target = (
            "tools.mcp.discovery.discover_mcp_tools"
            if importlib.util.find_spec("tools.mcp.discovery") is not None
            else "tools.mcp.manager.discover_mcp_tools"
        )
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch(mcp_target, return_value=[]), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider",
                   return_value={
                       "api_key": "test-key",
                       "base_url": "https://example.invalid/v1",
                       "provider": "openrouter",
                       "api_mode": "chat_completions",
                   }), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver_result), \
             patch("run_agent.AIAgent") as mock_agent_cls:
            mock_agent = MagicMock()
            mock_agent.session_api_calls = 0
            mock_agent.run_conversation.side_effect = exc
            mock_agent_cls.return_value = mock_agent
            sched.run_one_job(snap)
            sched.drain_delivery_queue(adapters={}, loop=None)

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])

        # Episode 1: scheduled run 1 + 3 automatic re-runs (ladder exhausts on rung 3).
        _run_once(cron_jobs.get_job(job["id"]), exc=_ConnectError("network unreachable"), is_ladder_rung=False)
        assert deliveries == []
        assert cron_jobs.get_job(job["id"])["failure_streak"] == 1
        assert cron_jobs.get_job(job["id"]).get(STATE_KEY, {}).get("attempt") == 1

        for expected_streak in (2, 3, 4):
            _run_once(cron_jobs.get_job(job["id"]), exc=_ConnectError("network unreachable"), is_ladder_rung=True)
            stored = cron_jobs.get_job(job["id"])
            assert stored["failure_streak"] == expected_streak
            assert deliveries == [], (
                f"retry ladder rung (failure_streak={expected_streak}) must not alert under N=3"
            )
        # Ladder exhausted and cleared; only 1 scheduled run failed so far.
        stored = cron_jobs.get_job(job["id"])
        assert STATE_KEY not in stored
        assert (stored.get("failure_alert_state") or {}).get("scheduled_failures") == 1

        # Episode 2 (scheduled run 2): still withheld (2/3).
        _run_once(stored, exc=RuntimeError("ConnectTimeout: blip 2"), is_ladder_rung=False)
        assert deliveries == []
        assert (cron_jobs.get_job(job["id"]).get("failure_alert_state") or {}).get("scheduled_failures") == 2

        # Episode 3 (scheduled run 3): reaches N=3 -> alerts once.
        _run_once(cron_jobs.get_job(job["id"]), exc=RuntimeError("ConnectTimeout: blip 3"), is_ladder_rung=False)
        assert len(deliveries) == 1
        assert (cron_jobs.get_job(job["id"]).get("failure_alert_state") or {}).get("scheduled_failures") == 3


# ── Review round 1: persistence, atomicity, handoff, drain race, recovery err, stale flag ──


def test_default_job_persists_no_threshold_keys_or_extra_save(monkeypatch, tmp_path, cron_owner):
    """Default (threshold-1) jobs must not persist failure_alert_sent or failure_alert_streak
    and must not perform an extra save_jobs write after alert delivery (MEDIUM 4)."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(id="default-clean", name="default clean")  # no failure_alert_after

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        orig_save = cron_jobs.save_jobs
        save_calls: list[list[dict]] = []

        def spy_save(jobs_list):
            save_calls.append([dict(j) for j in jobs_list])
            return orig_save(jobs_list)

        monkeypatch.setattr(cron_jobs, "save_jobs", spy_save)
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip")

        assert len(deliveries) == 1
        assert len(save_calls) == 1, f"failing default agent job must do 1 save (base), got {len(save_calls)}"
        stored = cron_jobs.get_job(job["id"])
        for forbidden in ("failure_alert_state", "failure_alert_sent", "failure_alert_streak"):
            assert forbidden not in stored
        for snapshot in save_calls:
            for rec in snapshot:
                for forbidden in ("failure_alert_state", "failure_alert_sent", "failure_alert_streak"):
                    assert forbidden not in rec

        # Same exact base save count (1) for a failing default no_agent script job.
        script_job = _make_job(id="default-script-clean", name="default script", no_agent=True, script="x.sh")
        cron_jobs.save_jobs([script_job])
        save_calls.clear()
        script_deliveries: list[tuple[str, bool]] = []

        def fake_script_deliver(jb, content, adapters=None, loop=None, *, for_failure=False):
            script_deliveries.append((content, bool(for_failure)))

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.scheduler.run_job", return_value=(False, "out", "", "Script exited with code 1")), \
             patch("cron.scheduler._deliver_result", side_effect=fake_script_deliver):
            sched.run_one_job(dict(script_job))
        assert len(script_deliveries) == 1
        assert len(save_calls) == 1, f"failing default script job must do 1 save (base), got {len(save_calls)}"
        assert "failure_alert_state" not in cron_jobs.get_job(script_job["id"])

        # Delivery queue schema is identical to base (no alert_streak_id column).
        import sqlite3
        with sqlite3.connect(tmp_path / "cron" / "deliveries.db") as conn:
            cols = {row[1] for row in conn.execute("PRAGMA table_info(deliveries)").fetchall()}
        assert "alert_streak_id" not in cols


def test_atomic_failure_alert_queued_in_single_mark_job_run_write(monkeypatch, tmp_path, cron_owner):
    """Direct delivery (no_agent) records failure_streak and alert_queued in the SAME
    save_jobs write inside mark_job_run."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(
        id="atomic-script", name="atomic script", no_agent=True, script="probe.sh",
        failure_alert_after=2, failure_streak=1,
        failure_alert_state={"streak_id": "s-atomic", "scheduled_failures": 1, "alert_queued": False},
    )

    def fake_deliver_result(jb, content, adapters=None, loop=None, *, for_failure=False):
        deliveries.append((content, bool(for_failure)))

    with cron_jobs.use_cron_store(tmp_path), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("cron.scheduler.run_job", return_value=(False, "out", "", "Script exited with code 1")), \
         patch("cron.scheduler._deliver_result", side_effect=fake_deliver_result):
        cron_jobs.save_jobs([job])
        orig_save = cron_jobs.save_jobs
        save_snapshots: list[dict] = []

        def spy_save(jobs_list):
            save_snapshots.append(dict(jobs_list[0]))
            return orig_save(jobs_list)

        monkeypatch.setattr(cron_jobs, "save_jobs", spy_save)
        sched.run_one_job(dict(job))

        assert len(deliveries) == 1
        assert len(save_snapshots) == 1, f"expected 1 atomic save, got {len(save_snapshots)}"
        assert save_snapshots[0]["failure_streak"] == 2
        assert (save_snapshots[0].get("failure_alert_state") or {}).get("alert_queued") is True


def test_stale_alert_queued_cleared_when_new_streak_starts(monkeypatch, tmp_path, cron_owner):
    """A stale alert_queued=True left over when failure_streak == 0 must be cleared when a
    new withheld streak starts so healing does not send a spurious recovery notice."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(
        id="stale-flag", name="stale flag job",
        failure_alert_after=3, failure_streak=0,
        failure_alert_state={"streak_id": "stale-s", "scheduled_failures": 3, "alert_queued": True},
    )

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 1")
        assert deliveries == []
        stored = cron_jobs.get_job(job["id"])
        assert stored["failure_streak"] == 1
        assert (stored.get("failure_alert_state") or {}).get("alert_queued") is False

        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert deliveries == [], "stale alert state must not trigger a recovery notice"


def test_cron_list_shows_inherited_global_threshold(tmp_path, monkeypatch, capsys):
    """``hermes cron list`` renders the effective threshold when inherited from global
    ``cron.failure_alert_after`` > 1 (LOW 6)."""
    monkeypatch.setattr("cron.jobs.CRON_DIR", tmp_path / "cron")
    monkeypatch.setattr("cron.jobs.JOBS_FILE", tmp_path / "cron" / "jobs.json")
    monkeypatch.setattr("cron.jobs.OUTPUT_DIR", tmp_path / "cron" / "output")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("cron:\n  failure_alert_after: 3\n")

    cron_jobs.create_job(prompt="Inherit check", schedule="every 10m", name="inherited job")
    cron_jobs.create_job(
        prompt="Critical check", schedule="every 10m", name="critical job",
        failure_alert_after=1,
    )
    parser = argparse.ArgumentParser(prog="hermes")
    subparsers = parser.add_subparsers(dest="command")
    build_cron_parser(subparsers, cmd_cron=cron_command)

    list_args = parser.parse_args(["cron", "list"])
    assert cron_command(list_args) == 0
    out = capsys.readouterr().out
    assert "after 3 consecutive failures (global)" in out
    assert "after 1 failure (immediate)" in out


# ── Review round 2: H1 blank answers (scheduler + receipt replay; N=1 unchanged) ──


def test_blank_answers_alert_at_threshold_on_scheduler_and_replay_while_default_stays_silent(
    monkeypatch, tmp_path, cron_owner,
):
    """Opted-in jobs (N>1) classify blank answers as failures BEFORE delivery composition on
    both the normal scheduler path and receipt replay; N=1 keeps exact legacy silence."""
    import json
    from cron.executions import create_execution
    from cron.scheduler_authority import journal_path, reconcile_pending

    _point_stores(monkeypatch, tmp_path)

    # 1. Scheduler path, N=2: two blank answers -> alert on run 2, then recovery on run 3.
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(id="blank-opted-in", name="blank opted in", failure_alert_after=2)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="   \n\t ")
        assert deliveries == []
        assert cron_jobs.get_job(job["id"])["failure_streak"] == 1

        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="   ")
        assert len(deliveries) == 1
        assert deliveries[0][1] is True
        assert cron_jobs.get_job(job["id"])["failure_streak"] == 2

        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 2
        assert "working again" in deliveries[1][0].lower()

    # 2. Receipt replay path (reconcile_pending), N=2: blank answer on 2nd failure alerts.
    replay_deliveries: list[tuple[str, bool]] = []
    replay_job = _make_job(
        id="blank-replay", name="blank replay", failure_alert_after=2,
        failure_streak=1,
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([replay_job])
        exec_id = create_execution(replay_job["id"], source="direct")["id"]
        jpath = journal_path(replay_job["id"], exec_id)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps({
            "params": {"job_id": replay_job["id"], "request_id": exec_id, "extra_prompt": None},
            "receipt": {"session_id": "s1", "admission_id": "a1"},
        }))
        fake_state = {
            "status": "terminal",
            "result": [True, "# out\n", "   \n", None],
            "job": dict(replay_job),
            "job_flags": {},
        }

        class _FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def rpc(self, method, **kwargs):
                assert method == "cron.recover"
                return fake_state

        def fake_deliver_result(jb, content, adapters=None, loop=None, *, for_failure=False):
            replay_deliveries.append((content, bool(for_failure)))

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.executions.execution_owner_live", return_value=False), \
             patch("gateway.session_cron.owner_for_home", return_value=None), \
             patch("hermes_cli.gateway_client.connect_gateway", return_value=_FakeClient()), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver_result):
            reconcile_pending(allow_connect=True)
            sched.drain_delivery_queue(adapters={}, loop=None)

        assert len(replay_deliveries) == 1
        assert replay_deliveries[0][1] is True
        assert cron_jobs.get_job(replay_job["id"])["failure_streak"] == 2

    # 3. Default N=1 job: blank answer keeps exact legacy behaviour (silent, last_status="error").
    default_deliveries: list[tuple[str, bool]] = []
    default_job = _make_job(id="blank-default", name="blank default")
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([default_job])
        _run_agent_tick(default_job["id"], tmp_path, default_deliveries, final_response="   ")
        assert default_deliveries == []
        stored = cron_jobs.get_job(default_job["id"])
        assert stored["last_status"] == "error"
        assert stored["failure_streak"] == 1


# ── Review round 2: H2 gateway owner boundary preserves immediate-alert flags ──


def test_gateway_owner_boundary_preserves_opaque_auth_and_scanner_blocks(
    monkeypatch, tmp_path, cron_owner,
):
    """Both an opaque non-retryable AuthError (zero hint words in error text) and a
    CronPromptInjectionBlocked verdict must cross gateway/session_cron.execute() and
    alert immediately on run 1 under N=3."""
    from cron.failure_alert_threshold import IMMEDIATE_ALERT_AUTH_PATTERNS
    from hermes_cli.auth_constants import AuthError

    _point_stores(monkeypatch, tmp_path)
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
        "cron:\n  preflight: false\n"
    )
    mcp_target = (
        "tools.mcp.discovery.discover_mcp_tools"
        if importlib.util.find_spec("tools.mcp.discovery") is not None
        else "tools.mcp.manager.discover_mcp_tools"
    )

    # 1. Opaque credential AuthError with NO hint words in formatted error text.
    opaque_exc = AuthError(
        "Subject principal rejected by upstream policy engine.",
        provider="nous", code="invalid_grant", relogin_required=False, retryable=False,
    )
    auth_deliveries: list[tuple[str, bool]] = []
    auth_job = _make_job(id="owner-opaque-auth", name="owner opaque auth", failure_alert_after=3)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([auth_job])

        def fake_deliver_auth(jb, content, adapters=None, loop=None, *, for_failure=False):
            auth_deliveries.append((content, bool(for_failure)))

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch(mcp_target, return_value=[]), \
             patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=opaque_exc), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver_auth):
            sched.run_one_job(dict(cron_jobs.get_job(auth_job["id"])))
            sched.drain_delivery_queue(adapters={}, loop=None)

        stored_auth = cron_jobs.get_job(auth_job["id"])
        err_lower = (stored_auth.get("last_error") or "").lower()
        assert not any(p in err_lower for p in IMMEDIATE_ALERT_AUTH_PATTERNS), err_lower
        assert len(auth_deliveries) == 1, "opaque AuthError must survive owner boundary and alert"
        assert auth_deliveries[0][1] is True

    # 2. Prompt-injection scanner block crossing gateway/session_cron.execute().
    scan_deliveries: list[tuple[str, bool]] = []
    scan_job = _make_job(id="owner-scanner-block", name="owner scanner block", failure_alert_after=3)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([scan_job])

        def fake_deliver_scan(jb, content, adapters=None, loop=None, *, for_failure=False):
            scan_deliveries.append((content, bool(for_failure)))

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("hermes_cli.env_loader.load_hermes_dotenv"), \
             patch("hermes_cli.env_loader.reset_secret_source_cache"), \
             patch("cron.scheduler._build_job_prompt",
                   side_effect=sched.CronPromptInjectionBlocked("suspicious directive")), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver_scan):
            sched.run_one_job(dict(cron_jobs.get_job(scan_job["id"])))
            sched.drain_delivery_queue(adapters={}, loop=None)

        assert len(scan_deliveries) == 1, "scanner block must survive owner boundary and alert"
        assert scan_deliveries[0][1] is True

    # 3. Receipt replay (reconcile_pending) preserves job_flags on an opaque error.
    import json
    from cron.executions import create_execution
    from cron.scheduler_authority import journal_path, reconcile_pending

    replay_deliveries: list[tuple[str, bool]] = []
    replay_job = _make_job(id="owner-receipt-flag", name="owner receipt flag", failure_alert_after=3)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([replay_job])
        exec_id = create_execution(replay_job["id"], source="direct")["id"]
        jpath = journal_path(replay_job["id"], exec_id)
        jpath.parent.mkdir(parents=True, exist_ok=True)
        jpath.write_text(json.dumps({
            "params": {"job_id": replay_job["id"], "request_id": exec_id, "extra_prompt": None},
            "receipt": {"session_id": "s2", "admission_id": "a2"},
        }))
        fake_state = {
            "status": "terminal",
            "result": [False, "# failed\n", "", "RuntimeError: opaque upstream rejection"],
            "job": dict(replay_job),
            "job_flags": {"_auth_error_immediate": True},
        }

        class _FakeClient:
            async def __aenter__(self):
                return self

            async def __aexit__(self, *args):
                return False

            async def rpc(self, method, **kwargs):
                assert method == "cron.recover"
                return fake_state

        def fake_deliver_replay(jb, content, adapters=None, loop=None, *, for_failure=False):
            replay_deliveries.append((content, bool(for_failure)))

        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.executions.execution_owner_live", return_value=False), \
             patch("gateway.session_cron.owner_for_home", return_value=None), \
             patch("hermes_cli.gateway_client.connect_gateway", return_value=_FakeClient()), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver_replay):
            reconcile_pending(allow_connect=True)
            sched.drain_delivery_queue(adapters={}, loop=None)

        assert len(replay_deliveries) == 1
        assert replay_deliveries[0][1] is True


# ── Review round 2: M2 default preflight unchanged & M3 explicit HTTP 401 ───


def test_default_preflight_unchanged_for_retryable_auth_error(monkeypatch, tmp_path):
    """M2: default (N=1) jobs keep exact base preflight blocking on a retryable portal
    HTTP 503 AuthError; only opted-in (N>1) jobs defer it to threshold gating."""
    from cron.scheduler_preflight import _preflight_check_provider_key
    from hermes_cli.auth_constants import AuthError

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    (tmp_path / "config.yaml").write_text("cron:\n  preflight: true\n")
    portal_503 = AuthError(
        "Nous Portal is temporarily unavailable (HTTP 503).",
        provider="nous", code="temporarily_unavailable", retryable=True,
    )
    default_job = _make_job(id="pf-default", provider="nous")
    opted_in_job = _make_job(id="pf-opted-in", provider="nous", failure_alert_after=3)

    with patch("cron.scheduler._job_fallback_chain", return_value=[]), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider", side_effect=portal_503):
        default_verdict = _preflight_check_provider_key(default_job, {})
        opted_in_verdict = _preflight_check_provider_key(opted_in_job, {})

    assert default_verdict is not None and "provider credential missing" in default_verdict
    assert opted_in_verdict is None


def test_explicit_http_401_alerts_immediately_while_proxy_401_and_bare_403_stay_gated():
    """M3: explicit HTTP 401 auth verdicts alert immediately; proxy/connect 401 exceptions
    and ambiguous 403/status-less 'unauthorized' stay gated."""
    from cron.failure_alert_threshold import immediate_failure_class, should_withhold_failure_alert

    job = _make_job(failure_alert_after=3, failure_streak=0)
    for immediate_msg in (
        "HTTP 401 Unauthorized",
        "Error code: 401 - Unauthorized",
        "Provider returned status 401",
    ):
        assert immediate_failure_class(job, immediate_msg) == "auth", immediate_msg
        assert should_withhold_failure_alert(job, immediate_msg) is False, immediate_msg

    for transient_msg in (
        "HTTP 401: Authentication Error, All connection attempts failed",
        "HTTP 401: Connection refused",
        "HTTP 401: Cannot connect to upstream",
        "HTTP 403 Forbidden",
        "RuntimeError: unauthorized",
    ):
        assert immediate_failure_class(job, transient_msg) is None, transient_msg
        assert should_withhold_failure_alert(job, transient_msg) is True, transient_msg


# ── Review round 2: unified per-streak state (H3, M1, M4) ──────────────────


def _run_agent_tick_no_drain(
    job_id: str,
    tmp_path: Path,
    *,
    error: str | None = None,
    final_response: str = "[SILENT]",
) -> None:
    """Run one real scheduler tick WITHOUT draining the delivery queue yet."""
    stored = cron_jobs.get_job(job_id)
    assert stored is not None
    mcp_target = (
        "tools.mcp.discovery.discover_mcp_tools"
        if importlib.util.find_spec("tools.mcp.discovery") is not None
        else "tools.mcp.manager.discover_mcp_tools"
    )
    with cron_jobs.use_cron_store(tmp_path), \
         patch("cron.scheduler._hermes_home", tmp_path), \
         patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
         patch("hermes_cli.env_loader.load_hermes_dotenv"), \
         patch("hermes_cli.env_loader.reset_secret_source_cache"), \
         patch(mcp_target, return_value=[]), \
         patch("hermes_cli.runtime_provider.resolve_runtime_provider",
               return_value={
                   "api_key": "test-key",
                   "base_url": "https://example.invalid/v1",
                   "provider": "openrouter",
                   "api_mode": "chat_completions",
               }), \
         patch("run_agent.AIAgent") as mock_agent_cls:
        mock_agent = MagicMock()
        if error is not None:
            mock_agent.run_conversation.side_effect = RuntimeError(error)
        else:
            mock_agent.run_conversation.return_value = {"final_response": final_response}
        mock_agent_cls.return_value = mock_agent
        sched.run_one_job(dict(stored))


def test_one_alert_per_streak_and_failed_enqueue_retries_on_next_failure(
    monkeypatch, tmp_path, cron_owner,
):
    """Queue-based rule: one transient alert per streak (even across different error types or
    while undrained); non-transient errors still alert immediately; if the Nth alert's enqueue
    raises, alert_queued stays False and the next failure retries."""
    _point_stores(monkeypatch, tmp_path)

    # A. N=2: 2 DNS failures -> 1 alert; 3rd DB failure stays quiet; non-transient 401 still alerts.
    deliveries: list[tuple[str, bool]] = []
    job_a = _make_job(id="one-per-streak", name="one per streak", failure_alert_after=2)
    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job_a])
        _run_agent_tick(job_a["id"], tmp_path, deliveries, error="socket.gaierror: DNS failed 1")
        assert deliveries == []
        _run_agent_tick(job_a["id"], tmp_path, deliveries, error="socket.gaierror: DNS failed 2")
        assert len(deliveries) == 1
        _run_agent_tick(job_a["id"], tmp_path, deliveries, error="OperationalError: database connection reset")
        assert len(deliveries) == 1, "subsequent transient failure in same streak must stay quiet"
        _run_agent_tick(job_a["id"], tmp_path, deliveries, error="HTTP 401 Unauthorized")
        assert len(deliveries) == 2, "non-transient class must still alert immediately"

    # B. If the Nth failure's enqueue raises, do NOT mark alert_queued and do NOT crash-deliver;
    # the next failure retries enqueue and succeeds.
    retry_deliveries: list[tuple[str, bool]] = []
    job_b = _make_job(id="enqueue-fails-retry", name="enqueue fails retry", failure_alert_after=2)
    orig_enqueue = delivery_queue.enqueue
    fail_once = {"active": True}

    def flaky_alert_enqueue(execution_id, jb, content, *, for_failure=False):
        if fail_once["active"] and for_failure:
            fail_once["active"] = False
            raise RuntimeError("deliveries.db temporarily locked")
        return orig_enqueue(execution_id, jb, content, for_failure=for_failure)

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job_b])
        _run_agent_tick(job_b["id"], tmp_path, retry_deliveries, error="ConnectTimeout: blip 1")
        with patch("cron.delivery_queue.enqueue", side_effect=flaky_alert_enqueue):
            _run_agent_tick(job_b["id"], tmp_path, retry_deliveries, error="ConnectTimeout: blip 2")
        assert retry_deliveries == []
        stored_b = cron_jobs.get_job(job_b["id"])
        assert stored_b["failure_streak"] == 2
        assert "blip 2" in (stored_b.get("last_error") or "")
        assert (stored_b.get("failure_alert_state") or {}).get("alert_queued") is False

        # Next failure retries enqueue cleanly and marks alert_queued=True.
        _run_agent_tick(job_b["id"], tmp_path, retry_deliveries, error="ConnectTimeout: blip 3")
        assert len(retry_deliveries) == 1
        assert (cron_jobs.get_job(job_b["id"]).get("failure_alert_state") or {}).get("alert_queued") is True


def test_recovery_idempotent_across_crash_after_enqueue_before_save(
    monkeypatch, tmp_path, cron_owner,
):
    """Simulated crash after recovery enqueue succeeds and before mark_job_run saves jobs.json:
    after restart, the next healthy run re-enqueues the same idempotent key and produces zero
    duplicate recovery notices."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(id="crash-before-save", name="crash before save", failure_alert_after=2)

    def fake_deliver(jb, content, adapters=None, loop=None, *, for_failure=False):
        deliveries.append((content, bool(for_failure)))

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 1")
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 2")
        assert len(deliveries) == 1
        streak_before = cron_jobs.get_job(job["id"])["failure_alert_state"]
        assert streak_before["alert_queued"] is True

        # Run 3 succeeds and enqueues recovery, then crashes before mark_job_run persists.
        with patch("cron.scheduler.mark_job_run", side_effect=RuntimeError("simulated crash before save")):
            _run_agent_tick_no_drain(job["id"], tmp_path, final_response="[SILENT]")

        # jobs.json still reflects the alerted streak (crash prevented save), while deliveries.db
        # already holds the idempotent recovery row.
        assert cron_jobs.get_job(job["id"])["failure_streak"] == 2
        assert cron_jobs.get_job(job["id"])["failure_alert_state"]["streak_id"] == streak_before["streak_id"]

        # Drain delivers the recovery notice from run 3.
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver):
            assert sched.drain_delivery_queue(adapters={}, loop=None) == 1
        assert len(deliveries) == 2
        assert "working again" in deliveries[1][0].lower()

        # After restart, run 4 succeeds -> re-uses the exact same recovery key (deduped in SQLite),
        # clears jobs.json state, and sends ZERO duplicate recovery notices.
        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 2, f"crash before save must not duplicate recovery: {deliveries!r}"
        healed = cron_jobs.get_job(job["id"])
        assert healed["failure_streak"] == 0
        assert "failure_alert_state" not in healed


def test_recovery_enqueue_error_persists_pending_recovery_and_retries_until_success(
    monkeypatch, tmp_path, cron_owner,
):
    """A transient failure while enqueueing the recovery notice must NOT break primary
    delivery and must persist pending_recovery in jobs.json to retry idempotently on the
    next tick/drain until enqueue succeeds."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(
        id="rec-retry", name="recovery retry",
        deliver="slack:reports", failure_alert_after=2,
    )
    orig_enqueue = delivery_queue.enqueue
    fail_recovery = {"active": True}

    def flaky_enqueue(execution_id, jb, content, *, for_failure=False):
        if fail_recovery["active"] and str(execution_id).endswith(":recovery"):
            raise RuntimeError("recovery queue temporarily unavailable")
        return orig_enqueue(execution_id, jb, content, for_failure=for_failure)

    def fake_deliver(jb, content, adapters=None, loop=None, *, for_failure=False):
        deliveries.append((content, bool(for_failure)))

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 1")
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 2")
        assert len(deliveries) == 1

        # Healthy run while recovery enqueue fails: primary report still delivers, pending_recovery persisted.
        with patch("cron.delivery_queue.enqueue", side_effect=flaky_enqueue):
            _run_agent_tick(job["id"], tmp_path, deliveries, final_response="Healthy report")
        assert deliveries[1] == ("Healthy report", False)
        assert len(deliveries) == 2
        stored = cron_jobs.get_job(job["id"])
        assert stored["last_status"] == "ok"
        assert stored["failure_streak"] == 0
        assert (stored.get("failure_alert_state") or {}).get("pending_recovery"), (
            f"pending_recovery must be persisted after enqueue error: {stored!r}"
        )

        # Retry while queue is still failing: stays pending, no duplicate primary delivery.
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.delivery_queue.enqueue", side_effect=flaky_enqueue), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver):
            sched.drain_delivery_queue(adapters={}, loop=None)
        assert len(deliveries) == 2
        assert (cron_jobs.get_job(job["id"]).get("failure_alert_state") or {}).get("pending_recovery")

        # Queue recovers: next drain flushes pending_recovery once and clears persisted state.
        fail_recovery["active"] = False
        with patch("cron.scheduler._hermes_home", tmp_path), \
             patch("cron.scheduler_delivery._resolve_origin", return_value=None), \
             patch("cron.scheduler._deliver_result", side_effect=fake_deliver):
            sched.drain_delivery_queue(adapters={}, loop=None)
            sched.drain_delivery_queue(adapters={}, loop=None)
        assert len(deliveries) == 3
        assert deliveries[2][1] is True and "working again" in deliveries[2][0].lower()
        assert "failure_alert_state" not in cron_jobs.get_job(job["id"])


# ── Review round 3: gate gateway flags on effective N > 1 (Codex r2 LOW) ───


def test_default_gateway_result_and_receipt_omit_threshold_flags(monkeypatch, tmp_path):
    """Default (N=1) jobs crossing gateway.session_cron.execute() must omit the three
    threshold-alert flags so their canonical result and receipt match base byte-for-byte;
    opted-in (N>1) jobs still export them."""
    import asyncio
    import json
    from types import SimpleNamespace
    from uuid import uuid4

    from gateway.session_contract import SessionRef
    from gateway.session_cron import execute
    from hermes_cli.auth_constants import AuthError
    from persistence_assembly import open_persistence, profile_scope
    from tests.fixtures.storage_seed import seed_session

    _point_stores(monkeypatch, tmp_path)
    (tmp_path / "config.yaml").write_text(
        "platforms:\n  slack:\n    enabled: true\n    token: xoxb-test\n"
        "cron:\n  preflight: false\n"
    )
    mcp_target = (
        "tools.mcp.discovery.discover_mcp_tools"
        if importlib.util.find_spec("tools.mcp.discovery") is not None
        else "tools.mcp.manager.discover_mcp_tools"
    )

    def _run_via_owner(job_dict, *, patch_ctx):
        store = open_persistence(profile_scope(home=tmp_path))
        identity = uuid4().hex
        ref = SessionRef("test-profile", "cron-" + identity)
        seed_session(store, ref.session_id, "cron")
        authority = SimpleNamespace(
            persistence=store,
            sessions={ref.session_id: SimpleNamespace(source=SimpleNamespace(user_id="cron-owner"))},
            pending_results={},
        )
        row = {
            "admission_id": identity, "request_id": identity,
            "principal_id": "cron-owner", "owner_epoch": 1, "generation": 1,
            "payload": {"text": ""},
        }
        policy = SimpleNamespace(request_json=json.dumps({
            "cron_job": job_dict, "extra_prompt": None, "request_id": identity,
        }))

        async def _go():
            try:
                await execute(authority, ref, row, policy)
            except RuntimeError:
                if identity not in authority.pending_results:
                    raise
            return authority.pending_results[identity]["result"]

        try:
            with patch_ctx:
                return asyncio.run(_go())
        finally:
            store.close()

    import contextlib

    def _scanner_patches():
        return contextlib.ExitStack()

    # 1. Default N=1 job hitting scanner block -> cron_job_flags == {}.
    default_scan = _make_job(id="gw-default-scan", name="default scan")
    opted_scan = _make_job(id="gw-opted-scan", name="opted scan", failure_alert_after=3)
    with _scanner_patches() as stack:
        stack.enter_context(patch("cron.scheduler._hermes_home", tmp_path))
        stack.enter_context(patch("hermes_cli.env_loader.load_hermes_dotenv"))
        stack.enter_context(patch("hermes_cli.env_loader.reset_secret_source_cache"))
        stack.enter_context(patch(
            "cron.scheduler._build_job_prompt",
            side_effect=sched.CronPromptInjectionBlocked("blocked"),
        ))
        res_default = _run_via_owner(default_scan, patch_ctx=contextlib.nullcontext())
        res_opted = _run_via_owner(opted_scan, patch_ctx=contextlib.nullcontext())

    assert res_default["cron_job_flags"] == {}
    assert res_opted["cron_job_flags"] == {"_prompt_injection_blocked": True}

    # 2. Default N=1 job hitting opaque AuthError -> cron_job_flags == {}.
    opaque_exc = AuthError(
        "Subject principal rejected.", provider="nous",
        code="invalid_grant", relogin_required=False, retryable=False,
    )
    default_auth = _make_job(id="gw-default-auth", name="default auth")
    opted_auth = _make_job(id="gw-opted-auth", name="opted auth", failure_alert_after=3)
    with contextlib.ExitStack() as stack:
        stack.enter_context(patch("cron.scheduler._hermes_home", tmp_path))
        stack.enter_context(patch("hermes_cli.env_loader.load_hermes_dotenv"))
        stack.enter_context(patch("hermes_cli.env_loader.reset_secret_source_cache"))
        stack.enter_context(patch(mcp_target, return_value=[]))
        stack.enter_context(patch(
            "hermes_cli.runtime_provider.resolve_runtime_provider",
            side_effect=opaque_exc,
        ))
        res_default_auth = _run_via_owner(default_auth, patch_ctx=contextlib.nullcontext())
        res_opted_auth = _run_via_owner(opted_auth, patch_ctx=contextlib.nullcontext())

    assert res_default_auth["cron_job_flags"] == {}
    assert res_opted_auth["cron_job_flags"] == {"_auth_error_immediate": True}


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


