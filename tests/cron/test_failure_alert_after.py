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
        assert not stored.get("failure_alert_sent")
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
        assert stored.get("failure_alert_sent") is True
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
        assert cron_jobs.get_job(job["id"]).get("failure_alert_sent") is True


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
        assert cron_jobs.get_job(job["id"]).get("failure_alert_sent") is True


def test_script_timeout_with_auth_in_filename_is_still_withheld(monkeypatch, tmp_path):
    """A script timeout whose path contains 'auth' must not be misclassified as an auth error."""
    from cron.failure_alert_threshold import should_withhold_failure_alert

    job = _make_job(failure_alert_after=3, no_agent=True, failure_streak=0)
    err = "Script timed out after 3600s: /home/user/.hermes/scripts/check_auth_health.py"
    assert should_withhold_failure_alert(job, err) is True


# ── Recovery notice gating ─────────────────────────────────────────────────


def test_recovery_notice_only_after_delivered_alert(monkeypatch, tmp_path, cron_owner):
    """Recovery notice fires after a delivered alert (even on a [SILENT] green run), clears on
    the next green run, and never fires if the alert delivery itself failed."""
    _point_stores(monkeypatch, tmp_path)
    deliveries: list[tuple[str, bool]] = []
    job = _make_job(failure_alert_after=2)

    with cron_jobs.use_cron_store(tmp_path):
        cron_jobs.save_jobs([job])
        # Fail twice -> alert delivered on run 2.
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 1")
        assert len(deliveries) == 0
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 2")
        assert len(deliveries) == 1
        assert cron_jobs.get_job(job["id"]).get("failure_alert_sent") is True

        # Recover on run 3 with [SILENT] -> sends exactly one recovery notice on failure lane.
        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 2
        recovery_text, for_failure = deliveries[1]
        assert for_failure is True
        assert "working again" in recovery_text.lower()
        assert cron_jobs.get_job(job["id"])["failure_streak"] == 0
        assert not cron_jobs.get_job(job["id"]).get("failure_alert_sent")

        # Subsequent silent green run -> nothing delivered.
        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 2

        # If the alert delivery at run N itself failed, no recovery notice should follow.
        _run_agent_tick(job["id"], tmp_path, deliveries, error="ConnectTimeout: blip 3")
        _run_agent_tick(
            job["id"], tmp_path, deliveries,
            error="ConnectTimeout: blip 4", delivery_fails=True,
        )
        assert not cron_jobs.get_job(job["id"]).get("failure_alert_sent")
        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 2, "must not send recovery notice when alert delivery failed"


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
        assert not reloaded.get("failure_alert_sent")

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
        assert reloaded.get("failure_alert_sent") is True

        _run_agent_tick(job["id"], tmp_path, deliveries, final_response="[SILENT]")
        assert len(deliveries) == 2
        assert "working again" in deliveries[1][0].lower()
        reloaded = cron_jobs.load_jobs()[0]
        assert reloaded["failure_streak"] == 0
        assert "failure_alert_sent" not in reloaded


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


def test_no_agent_direct_delivery_threshold_and_recovery(monkeypatch, tmp_path, cron_owner):
    """no_agent script jobs use direct delivery (not delivery_queue); threshold withholding,
    Nth-run alert, and recovery notice on silent green run all work on that path too."""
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

        assert len(deliveries) == 2
        assert deliveries[0][1] is True and "failed" in deliveries[0][0].lower()
        assert deliveries[1][1] is True and "working again" in deliveries[1][0].lower()
        final_job = cron_jobs.get_job(job["id"])
        assert final_job["failure_streak"] == 0
        assert "failure_alert_sent" not in final_job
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
        assert cron_jobs.get_job(job["id"]).get("failure_alert_sent") is True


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
        provider="nous", code="invalid_grant", relogin_required=True, retryable=False,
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
        assert stored.get("failure_alert_streak") == 1

        # Episode 2 (scheduled run 2): still withheld (2/3).
        _run_once(stored, exc=RuntimeError("ConnectTimeout: blip 2"), is_ladder_rung=False)
        assert deliveries == []
        assert cron_jobs.get_job(job["id"]).get("failure_alert_streak") == 2

        # Episode 3 (scheduled run 3): reaches N=3 -> alerts once.
        _run_once(cron_jobs.get_job(job["id"]), exc=RuntimeError("ConnectTimeout: blip 3"), is_ladder_rung=False)
        assert len(deliveries) == 1
        assert cron_jobs.get_job(job["id"]).get("failure_alert_streak") == 3



