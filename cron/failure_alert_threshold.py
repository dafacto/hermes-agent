"""Per-job and global consecutive-failure alert threshold (``failure_alert_after``).

Flapping jobs hit one-off transient failures (connect timeouts, DNS ``gaierror``,
incomplete upstream responses). When a job sets ``failure_alert_after: N`` (or
inherits a global ``cron.failure_alert_after: N`` > 1), failure *delivery* is
withheld until ``failure_streak`` reaches N consecutive failed runs, while run
history, ``failure_streak``, ``last_failure``, and ``cron_incidents`` are still
recorded normally.

Non-transient failure classes (config/preflight blocks, auth/credential errors,
billing exhaustion, invalid/unentitled models, policy/region/TLS/prompt blocks)
bypass the threshold and alert immediately on run 1.

When an opted-in job (effective threshold > 1) recovers, a "working again"
recovery notice is queued on the failure delivery lane ONLY if a failure alert
was queued (or handed to delivery) in that failing streak. Jobs that do not opt
in (effective threshold == 1) keep byte-identical behaviour and persist no new
keys.
"""

from __future__ import annotations

import logging
import re
import uuid
from typing import Any, Optional

logger = logging.getLogger("cron.scheduler")

FIELD_NAME = "failure_alert_after"
ALERT_STATE_FIELD = "failure_alert_state"
_LEGACY_ALERT_FIELDS = ("failure_alert_sent", "failure_alert_streak")
DEFAULT_FAILURE_ALERT_AFTER = 1

# Single source of truth for non-transient provider/API failure classes that
# alert immediately regardless of ``failure_alert_after``. Each requires
# operator action and will not self-heal on retry:
#   - auth / auth_permanent: invalid/expired/revoked credentials or 401/403
#   - billing: 402 / credits exhausted / spend cap exceeded
#   - model_not_found / model_entitlement: dead slug or account lacks access
#   - region_blocked / provider_policy_blocked / data_policy_denied: static policy blocks
#   - reasoning_configuration: invalid reasoning_effort for model/workspace
#   - ssl_cert_verification: deterministic TLS/CA chain failure
#
# Deliberately NOT listed (gated by failure_alert_after):
#   - timeout, server_error, overloaded, rate_limit, upstream_rate_limit,
#     incomplete_response, upstream_blocked (transient transport/WAF/quota flaps)
#   - content_policy_blocked, guardrail_blocked, context_overflow,
#     payload_too_large, image_too_large, image_corrupt, format_error, etc.
#     (input-dependent per-run failures)
#   - unknown (script exit != 0, DNS gaierror, connect errors, stalls)
IMMEDIATE_ALERT_FAILOVER_REASONS: frozenset[str] = frozenset({
    "auth",
    "auth_permanent",
    "billing",
    "model_not_found",
    "model_entitlement",
    "region_blocked",
    "provider_policy_blocked",
    "data_policy_denied",
    "reasoning_configuration",
    "ssl_cert_verification",
})

# Concrete credential/login hints required to treat an ``auth`` classification
# (or plain text without a structured AuthError) as a non-transient failure.
# Bare HTTP 403 / "forbidden" / "unauthorized" (e.g. a transient CDN/WAF 403)
# and generic "AuthError:" prefixes (which also wrap retryable OAuth/portal
# network errors) are deliberately excluded.
IMMEDIATE_ALERT_AUTH_PATTERNS: tuple[str, ...] = (
    "no credentials stored",
    "credentials missing",
    "credential missing",
    "re-authenticate",
    "not logged in",
    "api key not set",
    "missing api key",
    "invalid api key",
    "invalid_api_key",
    "incorrect api key provided",
    "api key not valid",
    "api_key_invalid",
    "api key expired",
    "expired api key",
    "api key revoked",
    "revoked api key",
    "token expired",
    "token revoked",
    "invalid token",
    "access token has been revoked",
    "gateway_auth_failed",
    "authentication failed",
)

# AuthError codes that represent temporary upstream/network unavailability
# rather than a broken credential (even when ``retryable`` is left None).
_TRANSIENT_AUTH_ERROR_CODES: frozenset[str] = frozenset({
    "temporarily_unavailable",
    "upstream_blocked",
    "qwen_refresh_unreachable",
})

_STALL_TIMEOUT_RE = re.compile(r"idle for \d+s\s*\(limit \d+s\)")
_EXPLICIT_HTTP_401_RE = re.compile(
    r"\bhttp(?:/\d+(?:\.\d+)?)?\s+(?:error\s+)?401\b|\b(?:status|code|error\s+code)[:\s]+401\b",
    re.IGNORECASE,
)

# Warn once per distinct corrupt persisted value (mirrors cron/jobs_time.py).
_warned: set[str] = set()


def reset_warning_state() -> None:
    """Forget which corrupt values were already warned about (tests, config reloads)."""
    _warned.clear()


def _warn_once(scope: str, value: Any, detail: str) -> None:
    key = f"{scope}:{value!r}"
    if key in _warned:
        return
    _warned.add(key)
    logger.warning(
        "%s %r is invalid (%s); falling back to %d.",
        scope, value, detail, DEFAULT_FAILURE_ALERT_AFTER,
    )


def normalize_failure_alert_after(value: Any) -> Optional[int]:
    """Validate ``failure_alert_after`` (int >= 1, or None/blank to inherit)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(
            "failure_alert_after must be an integer >= 1 (1 = alert on first failure), "
            "not a boolean."
        )
    if isinstance(value, str):
        stripped = value.strip()
        if not stripped:
            return None
        if not stripped.lstrip("+-").isdigit():
            raise ValueError(
                f"failure_alert_after must be an integer >= 1, not {value!r}."
            )
    try:
        threshold = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"failure_alert_after must be an integer >= 1, not {value!r}."
        ) from exc
    if isinstance(value, float) and value != threshold:
        raise ValueError(
            f"failure_alert_after must be an integer >= 1, not {value!r}."
        )
    if threshold < 1:
        raise ValueError(
            f"failure_alert_after must be an integer >= 1 (1 = alert on first failure), "
            f"got {threshold}."
        )
    return threshold


def prune_inherited_alert_threshold(record: dict[str, Any]) -> None:
    """Drop an explicitly cleared ``failure_alert_after`` key instead of storing null."""
    if FIELD_NAME in record and record.get(FIELD_NAME) is None:
        record.pop(FIELD_NAME, None)


def global_failure_alert_after() -> int:
    """Read ``cron.failure_alert_after`` from config (default 1 = immediate)."""
    from hermes_cli.config_backend import ConfigBackendUnavailable

    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
    except (Exception, ConfigBackendUnavailable):
        logger.debug("Failed reading cron.failure_alert_after from config", exc_info=True)
        return DEFAULT_FAILURE_ALERT_AFTER
    cron_cfg = cfg.get("cron") if isinstance(cfg, dict) else None
    raw = cron_cfg.get(FIELD_NAME) if isinstance(cron_cfg, dict) else None
    if raw is None:
        return DEFAULT_FAILURE_ALERT_AFTER
    try:
        resolved = normalize_failure_alert_after(raw)
    except ValueError as exc:
        _warn_once("cron.failure_alert_after", raw, str(exc))
        return DEFAULT_FAILURE_ALERT_AFTER
    return resolved if resolved is not None else DEFAULT_FAILURE_ALERT_AFTER


def resolve_failure_alert_after(job: dict[str, Any]) -> int:
    """Effective threshold for *job*: per-job override wins, else ``cron.failure_alert_after``."""
    raw = job.get(FIELD_NAME)
    if raw is not None:
        try:
            resolved = normalize_failure_alert_after(raw)
            if resolved is not None:
                return resolved
        except ValueError as exc:
            _warn_once(f"job.{FIELD_NAME}", raw, str(exc))
    return global_failure_alert_after()


def is_transient_auth_error(exc: BaseException) -> bool:
    """True when an ``AuthError`` reflects a temporary upstream/network/rate-limit condition
    rather than a missing, expired, or revoked credential."""
    from cron.scheduler_preflight import _is_transient_provider_resolve_error
    from hermes_cli.auth import AuthError, is_rate_limited_auth_error

    if not isinstance(exc, AuthError):
        return False
    if getattr(exc, "retryable", None) is True or is_rate_limited_auth_error(exc):
        return True
    if str(getattr(exc, "code", "") or "").strip() in _TRANSIENT_AUTH_ERROR_CODES:
        return True
    return _is_transient_provider_resolve_error(exc)


def record_exception_alert_metadata(job: dict[str, Any], exc: BaseException) -> None:
    """Inspect *exc* (and its cause chain) for a structured ``AuthError`` and stamp the
    transient/immediate verdict on the in-flight *job* dict."""
    from hermes_cli.auth import AuthError

    seen: set[int] = set()
    cur: Optional[BaseException] = exc
    while cur is not None and id(cur) not in seen:
        seen.add(id(cur))
        if isinstance(cur, AuthError):
            if is_transient_auth_error(cur):
                job["_auth_error_transient"] = True
            else:
                job["_auth_error_immediate"] = True
            return
        cur = cur.__cause__ or cur.__context__


def immediate_failure_class(
    job: dict[str, Any],
    error: Any,
    *,
    blocked_config: bool = False,
    agent_declared: bool = False,
) -> Optional[str]:
    """Return the non-transient failure class name if this error must alert immediately, else None."""
    if blocked_config:
        return "blocked_config"
    if job.get("_prompt_injection_blocked"):
        return "prompt_injection_blocked"
    if job.get("_auth_error_immediate"):
        return "auth"
    if job.get("_auth_error_transient"):
        return None
    text = str(error or "").strip()
    if not text or agent_declared:
        return None
    from cron.jobs import EMPTY_PAYLOAD_ERROR
    from cron.jobs_invariants import NO_AGENT_WITHOUT_SCRIPT_ERROR

    if text in (NO_AGENT_WITHOUT_SCRIPT_ERROR, EMPTY_PAYLOAD_ERROR):
        return "unrunnable_auto_paused"
    lower = text.lower()
    # Deterministic scheduler/script timeout shapes precede keyword/classifier
    # inspection so a script path naming "auth" cannot misclassify a timeout.
    if lower.startswith("script timed out") or _STALL_TIMEOUT_RE.search(lower):
        return None
    from agent.error_classifier import _is_connect_flavored_refusal
    from cron.scheduler_failure_copy import (
        _HTTP_STATUS_IN_TEXT,
        classify_cron_failure_reason,
    )

    has_cred_hint = any(p in lower for p in IMMEDIATE_ALERT_AUTH_PATTERNS)
    reason = classify_cron_failure_reason(text)
    if reason == "auth":
        # Explicit HTTP 401 auth rejections (excluding connect/proxy refusals) alert
        # immediately; bare HTTP 403 / status-less "unauthorized" stay gated unless a
        # concrete credential hint is present.
        if not _is_connect_flavored_refusal(lower):
            status_match = _HTTP_STATUS_IN_TEXT.search(text)
            if (status_match is not None and int(status_match.group(1)) == 401) or (
                _EXPLICIT_HTTP_401_RE.search(text) is not None
            ):
                return "auth"
        return "auth" if has_cred_hint else None
    if job.get("no_agent"):
        if reason == "auth_permanent":
            return reason
        return "auth" if has_cred_hint else None
    if reason in IMMEDIATE_ALERT_FAILOVER_REASONS:
        return reason
    return "auth" if has_cred_hint else None


def _get_state(job: dict[str, Any]) -> dict[str, Any]:
    """Shallow copy of *job*'s persisted ``failure_alert_state`` dict (or empty dict)."""
    raw = job.get(ALERT_STATE_FIELD)
    return dict(raw) if isinstance(raw, dict) else {}


def _store_state(job: dict[str, Any], state: dict[str, Any]) -> None:
    """Persist non-empty ``failure_alert_state`` on *job*, or remove it cleanly when empty."""
    for legacy in _LEGACY_ALERT_FIELDS:
        job.pop(legacy, None)
    if not state.get("pending_recovery"):
        state.pop("pending_recovery", None)
    if state:
        job[ALERT_STATE_FIELD] = state
    else:
        job.pop(ALERT_STATE_FIELD, None)


def recovery_queue_key(job_id: str, streak_id: str) -> str:
    """Idempotent delivery-queue key for a streak's recovery notice."""
    return f"{job_id}:{streak_id}:recovery"


def _safe_prior_failures(raw: Any) -> int:
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 1
    return max(value, 1)


def stamp_queued_alert_streak_id(
    queued_job: dict[str, Any],
    job: dict[str, Any],
    execution_id: Optional[str],
    *,
    success: bool,
) -> None:
    """Stamp ``_failure_alert_streak_id`` onto *queued_job* for opted-in failure alerts.

    Default (N=1) jobs receive no extra keys so their queued payload stays byte-identical.
    """
    if success or resolve_failure_alert_after(job) <= 1:
        return
    sid = None
    if int(job.get("failure_streak") or 0) > 0:
        sid = _get_state(job).get("streak_id")
    sid = sid or execution_id
    if sid:
        queued_job["_failure_alert_streak_id"] = str(sid)


def record_direct_failure_alert_handoff(d: Any) -> None:
    """Record ``d.failure_alert_queued`` after a direct or external-worker delivery attempt."""
    if d.success:
        return
    from cron import scheduler

    job = d.job
    enqueued_by_worker = bool(job.pop("_failure_alert_enqueued", False))
    delivered_directly = (
        not d.delivery_error
        and not d.unresolved_origin
        and not job.get("_notification_all_targets_suppressed")
        and scheduler._normalize_deliver_value(
            scheduler._delivery_lane_value(job, for_failure=True)
        ) != "local"
    )
    if enqueued_by_worker or delivered_directly:
        d.failure_alert_queued = True


def should_mark_queued_incident_alerted(queued_job: dict[str, Any]) -> bool:
    """True when a delayed failure alert drain belongs to the job's current streak.

    Prevents a stale queued alert from re-marking an incident alerted after the job healed
    or moved onto a newer failing streak (which re-opened the same incident row).
    """
    queued_sid = queued_job.get("_failure_alert_streak_id")
    if not queued_sid:
        return True
    job_id = queued_job.get("id")
    if not job_id:
        return False
    try:
        from cron.jobs import get_job

        live = get_job(str(job_id))
    except Exception:
        logger.debug("Could not inspect live job %s during incident drain check", job_id, exc_info=True)
        return True
    if not isinstance(live, dict):
        return False
    live_sid = _get_state(live).get("streak_id")
    if live_sid and str(live_sid) != str(queued_sid):
        return False
    if int(live.get("failure_streak") or 0) == 0:
        # Allow the run-1 drain race (drain before mark_job_run updates last_run_at);
        # reject once a newer run completed and left the job healthy.
        return live.get("last_run_at") == queued_job.get("last_run_at")
    return True


def execution_failure_alert_was_queued(execution_id: Optional[str]) -> bool:
    """True when *execution_id* already has a non-suppressed row in ``delivery_queue``.

    Used during receipt replay when a crash happened after failure enqueue+drain and before
    ``mark_job_run`` (so incident cooldown now suppresses re-delivery, yet the alert WAS queued).
    """
    if not execution_id:
        return False
    try:
        from cron.delivery_queue import _path, get_status

        if not _path().exists():
            return False
        row = get_status(execution_id)
        return bool(row and row.get("status") != "suppressed")
    except Exception:
        logger.debug("Could not inspect delivery_queue for %s", execution_id, exc_info=True)
        return False


def threshold_mark_kwargs(d: Any, execution_id: Optional[str]) -> dict[str, Any]:
    """Keyword arguments to merge into ``mark_job_run`` for ``failure_alert_after`` state.

    Default (N=1) jobs return ``{}`` unless ``recovery_enqueued`` is False.
    """
    if d.success:
        return {"recovery_enqueued": False} if not d.recovery_enqueued else {}
    if resolve_failure_alert_after(d.job) <= 1:
        return {}
    if d.failure_alert_queued:
        return {"failure_alert_queued": True}
    if d.incident_acked and execution_failure_alert_was_queued(execution_id):
        return {"failure_alert_queued": True}
    return {}


def scheduled_failure_count(job: dict[str, Any]) -> int:
    """Consecutive failed scheduled runs including this run (excluding ``retry_unreachable``
    re-runs and manual extra fires). Falls back to ``failure_streak`` when state is absent."""
    from cron import extra_fire
    from cron.unreachable_retry import is_retry_run

    state = _get_state(job)
    if int(job.get("failure_streak") or 0) > 0 and "scheduled_failures" in state:
        base = int(state.get("scheduled_failures") or 0)
    else:
        base = int(job.get("failure_streak") or 0)
    return base if (is_retry_run(job) or extra_fire.is_extra(job)) else base + 1


def update_threshold_streak_on_run(
    job: dict[str, Any],
    *,
    success: bool,
    cancelled: bool,
    ladder_rung: bool,
    prior_streak: int,
    failure_alert_queued: bool = False,
    execution_id: Optional[str] = None,
    recovery_enqueued: bool = True,
    extra_fire: bool = False,
) -> None:
    """Advance or clear ``failure_alert_state`` atomically inside ``mark_job_run``.

    Default (threshold-1) jobs never persist ``failure_alert_state``.
    On recovery, active streak fields clear atomically; if the recovery enqueue itself raised,
    ``pending_recovery`` stays persisted so the next tick retries with the same idempotent key.
    """
    state = _get_state(job)
    if success:
        active_sid = state.pop("streak_id", None)
        sched_fails = state.pop("scheduled_failures", None)
        was_queued = bool(state.pop("alert_queued", False))
        if not recovery_enqueued and prior_streak > 0 and was_queued and active_sid:
            state["pending_recovery"] = {
                "streak_id": str(active_sid),
                "prior_failures": _safe_prior_failures(sched_fails or prior_streak),
            }
        _store_state(job, state)
        return
    if cancelled:
        return
    if resolve_failure_alert_after(job) <= 1:
        for active_key in ("streak_id", "scheduled_failures", "alert_queued"):
            state.pop(active_key, None)
        _store_state(job, state)
        return
    if prior_streak == 0:
        sid = execution_id or uuid.uuid4().hex
        base = 0
        was_queued = False
    else:
        sid = state.get("streak_id") or execution_id or uuid.uuid4().hex
        base = int(state["scheduled_failures"]) if "scheduled_failures" in state else prior_streak
        was_queued = bool(state.get("alert_queued"))
    state["streak_id"] = str(sid)
    state["scheduled_failures"] = base if (ladder_rung or extra_fire) else base + 1
    state["alert_queued"] = bool(was_queued or failure_alert_queued)
    _store_state(job, state)


def should_withhold_failure_alert(
    job: dict[str, Any],
    error: Any,
    *,
    blocked_config: bool = False,
    agent_declared: bool = False,
) -> bool:
    """True when *job*'s failure notice should be withheld.

    Non-transient classes always alert immediately. Otherwise, once an alert has been queued
    in this streak, further transient failures stay quiet; before an alert is queued, failures
    are withheld until ``scheduled_failure_count(job)`` reaches the threshold.
    """
    threshold = resolve_failure_alert_after(job)
    if threshold <= 1:
        return False
    if immediate_failure_class(
        job, error, blocked_config=blocked_config, agent_declared=agent_declared,
    ) is not None:
        return False
    if int(job.get("failure_streak") or 0) > 0 and _get_state(job).get("alert_queued"):
        return True
    # Delivery runs BEFORE mark_job_run updates streaks; exclude retry_unreachable re-runs.
    return scheduled_failure_count(job) < threshold


def should_send_recovery_notice(job: dict[str, Any]) -> bool:
    """True iff *job* opted into threshold > 1 and a failure alert was queued for this streak."""
    return (
        resolve_failure_alert_after(job) > 1
        and bool(_get_state(job).get("alert_queued"))
        and int(job.get("failure_streak") or 0) > 0
    )


def recovery_notice(job_name: str, job_id: str, prior_failures: int) -> str:
    """Plain-language "working again" notice sent on recovery after a queued failure alert."""
    del job_id  # reserved for parity with scheduler_failure_copy helpers
    runs = "1 failed run" if prior_failures <= 1 else f"{prior_failures} consecutive failed runs"
    return f"✅ Cron '{job_name}' is working again (recovered after {runs})."


def _recovery_lane_disabled(job: dict[str, Any]) -> bool:
    from cron import scheduler

    return (
        scheduler._origin_unresolved(job, for_failure=True)
        or scheduler._normalize_deliver_value(
            scheduler._delivery_lane_value(job, for_failure=True)
        ) == "local"
    )


def maybe_queue_recovery_notice(
    job: dict[str, Any],
    fence: Any,
    final_response: str,
) -> bool:
    """Queue a recovery notice on the failure lane when an alerted streak heals.

    All recoveries (agent and ``no_agent``) go through ``delivery_queue.enqueue`` with an
    idempotent key so restarts and concurrent flushes cannot duplicate them. Returns False
    ONLY when enqueueing raises (leaving primary delivery intact and persisting
    ``pending_recovery`` for the next tick).
    """
    if not str(final_response or "").strip() or not should_send_recovery_notice(job):
        return True
    if fence.lost() or _recovery_lane_disabled(job):
        return True
    from cron import scheduler
    from cron.delivery_queue import enqueue

    state = _get_state(job)
    streak_id = str(state.get("streak_id") or job.get("execution_id") or uuid.uuid4().hex)
    prior_failures = _safe_prior_failures(state.get("scheduled_failures") or job.get("failure_streak") or 1)
    notice = recovery_notice(job.get("name") or job["id"], job["id"], prior_failures)
    rec_key = recovery_queue_key(job["id"], streak_id)
    queued_job = {**job, "_recovery_notice": True, "_delivery_dedup_id": rec_key}
    try:
        with fence.side_effect_fence() as owns_delivery:
            if not owns_delivery:
                raise scheduler._FireClaimLostDuringSideEffect
            enqueue(
                rec_key,
                queued_job,
                notice,
                for_failure=True,
            )
        return True
    except scheduler._FireClaimLostDuringSideEffect:
        raise
    except Exception:
        logger.warning(
            "Recovery notice enqueue failed for job %s", job["id"], exc_info=True,
        )
        return False


def _flush_one_pending_recovery(job_id: str) -> bool:
    """Revalidate *job_id* under the store fence, enqueue its pending recovery if still valid,
    and clear ``pending_recovery`` atomically. Returns True iff a recovery was enqueued."""
    from cron.delivery_queue import enqueue
    from cron.jobs import _with_job, save_jobs

    def apply(jobs, _i, live_job):
        state = _get_state(live_job)
        pending = state.get("pending_recovery")
        if not isinstance(pending, dict):
            if "pending_recovery" in state:
                state.pop("pending_recovery", None)
                _store_state(live_job, state)
                save_jobs(jobs)
            return False
        sid = str(pending.get("streak_id") or "").strip()
        if not sid or resolve_failure_alert_after(live_job) <= 1 or _recovery_lane_disabled(live_job):
            state.pop("pending_recovery", None)
            _store_state(live_job, state)
            save_jobs(jobs)
            return False
        prior = _safe_prior_failures(pending.get("prior_failures"))
        notice = recovery_notice(live_job.get("name") or job_id, job_id, prior)
        rec_key = recovery_queue_key(job_id, sid)
        try:
            enqueue(
                rec_key,
                {**live_job, "_recovery_notice": True, "_delivery_dedup_id": rec_key},
                notice,
                for_failure=True,
            )
        except Exception:
            logger.warning("Pending recovery enqueue retry failed for job %s", job_id, exc_info=True)
            return False
        state.pop("pending_recovery", None)
        _store_state(live_job, state)
        save_jobs(jobs)
        return True

    return bool(_with_job(job_id, apply, False))


def flush_pending_recoveries() -> int:
    """Retry any persisted ``pending_recovery`` entry through ``delivery_queue.enqueue``.

    Each job is isolated and revalidated under the store fence so malformed records,
    deletions, threshold edits to N=1, or destination changes cannot abort the queue drain
    or deliver against a stale snapshot.
    """
    try:
        from cron.jobs import _current_cron_store, load_jobs

        jobs_file = _current_cron_store().jobs_file
        if not jobs_file.exists():
            return 0
        if '"pending_recovery"' not in jobs_file.read_text(encoding="utf-8-sig", errors="ignore"):
            return 0
        jobs = load_jobs()
    except Exception:
        logger.debug("Pending recovery scan skipped", exc_info=True)
        return 0

    flushed = 0
    for job in jobs:
        if not isinstance(job, dict):
            continue
        jid = job.get("id")
        if not jid or "pending_recovery" not in _get_state(job):
            continue
        try:
            if _flush_one_pending_recovery(str(jid)):
                flushed += 1
        except Exception:
            logger.warning("Pending recovery flush failed for job %s", jid, exc_info=True)
    return flushed
