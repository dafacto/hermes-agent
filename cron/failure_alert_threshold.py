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
recovery notice is sent on the failure delivery lane ONLY if a failure alert was
actually delivered for that failing streak (``failure_alert_sent``). Jobs that
do not opt in (effective threshold == 1) keep byte-identical behaviour.
"""

from __future__ import annotations

import logging
import re
from typing import Any, Optional

logger = logging.getLogger("cron.scheduler")

FIELD_NAME = "failure_alert_after"
ALERT_SENT_FIELD = "failure_alert_sent"
ALERT_STREAK_FIELD = "failure_alert_streak"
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
    try:
        from hermes_cli.config import load_config

        cfg = load_config() or {}
    except Exception:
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
    lower = text.lower()
    # Deterministic scheduler/script timeout shapes precede keyword/classifier
    # inspection so a script path naming "auth" cannot misclassify a timeout.
    if lower.startswith("script timed out") or _STALL_TIMEOUT_RE.search(lower):
        return None
    from cron.scheduler_failure_copy import (
        _HTTP_STATUS_IN_TEXT,
        classify_cron_failure_reason,
    )

    has_cred_hint = any(p in lower for p in IMMEDIATE_ALERT_AUTH_PATTERNS)
    reason = classify_cron_failure_reason(text)
    if reason == "auth":
        # Explicit HTTP 401 classified as auth (proxy/connect 401s are already routed
        # to "timeout" by classify_api_error) alerts immediately; bare HTTP 403 /
        # status-less "unauthorized" stay gated unless a concrete credential hint is present.
        status_match = _HTTP_STATUS_IN_TEXT.search(text)
        if status_match is not None and int(status_match.group(1)) == 401:
            return "auth"
        return "auth" if has_cred_hint else None
    if job.get("no_agent"):
        if reason == "auth_permanent":
            return reason
        return "auth" if has_cred_hint else None
    if reason in IMMEDIATE_ALERT_FAILOVER_REASONS:
        return reason
    return "auth" if has_cred_hint else None


def scheduled_failure_count(job: dict[str, Any]) -> int:
    """Consecutive failed scheduled runs including this run (excluding ``retry_unreachable``
    re-runs). Falls back to ``failure_streak`` when ``failure_alert_streak`` is absent."""
    from cron.unreachable_retry import is_retry_run

    raw_base = job.get(ALERT_STREAK_FIELD) if ALERT_STREAK_FIELD in job else job.get("failure_streak")
    base = int(raw_base or 0)
    return base if is_retry_run(job) else base + 1


def update_threshold_streak_on_run(
    job: dict[str, Any],
    *,
    success: bool,
    cancelled: bool,
    ladder_rung: bool,
    prior_streak: int,
    failure_alert_delivered: bool = False,
) -> None:
    """Advance or clear ``failure_alert_streak`` and ``failure_alert_sent`` atomically inside
    ``mark_job_run`` without altering ``failure_streak``.

    Default (threshold-1) jobs never persist ``failure_alert_streak`` or ``failure_alert_sent``.
    When a new failing streak starts (``prior_streak == 0``), any stale ``failure_alert_sent``
    marker is cleared before recording this run's delivery state.
    """
    if success:
        job.pop(ALERT_STREAK_FIELD, None)
        job.pop(ALERT_SENT_FIELD, None)
        return
    if cancelled:
        return
    if resolve_failure_alert_after(job) <= 1:
        job.pop(ALERT_STREAK_FIELD, None)
        job.pop(ALERT_SENT_FIELD, None)
        return
    if prior_streak == 0:
        job.pop(ALERT_SENT_FIELD, None)
        base = 0
    elif ALERT_STREAK_FIELD in job:
        base = int(job.get(ALERT_STREAK_FIELD) or 0)
    else:
        base = prior_streak
    job[ALERT_STREAK_FIELD] = base if ladder_rung else base + 1
    if failure_alert_delivered:
        job[ALERT_SENT_FIELD] = True


def should_withhold_failure_alert(
    job: dict[str, Any],
    error: Any,
    *,
    blocked_config: bool = False,
    agent_declared: bool = False,
) -> bool:
    """True when *job*'s failure notice should be withheld until ``failure_alert_after``."""
    threshold = resolve_failure_alert_after(job)
    if threshold <= 1:
        return False
    # Delivery runs BEFORE mark_job_run updates streaks; exclude retry_unreachable re-runs.
    streak = scheduled_failure_count(job)
    if streak >= threshold:
        return False
    return immediate_failure_class(
        job, error, blocked_config=blocked_config, agent_declared=agent_declared,
    ) is None


def should_record_failure_alert_delivered(job: dict[str, Any], delivery_outcome: Optional[str]) -> bool:
    """True when a delivered failure alert should persist ``failure_alert_sent`` on *job*."""
    return delivery_outcome == "delivered" and resolve_failure_alert_after(job) > 1


def mark_failure_alert_delivered(job_id: Optional[str]) -> bool:
    """Durably record that a failure alert actually left the process for the active failing streak.

    Only arms ``failure_alert_sent`` when effective threshold > 1 and ``failure_streak > 0`` so
    default jobs gain no new persisted state and a late drain after recovery cannot arm a stale flag.
    """
    if not job_id:
        return False
    try:
        from cron.jobs import _with_job, save_jobs

        def apply(jobs, _i, job):
            if resolve_failure_alert_after(job) <= 1 or int(job.get("failure_streak") or 0) <= 0:
                return False
            if job.get(ALERT_SENT_FIELD):
                return True
            job[ALERT_SENT_FIELD] = True
            save_jobs(jobs)
            return True

        return bool(_with_job(str(job_id), apply, False))
    except Exception:
        logger.debug("Failed recording %s for job %s", ALERT_SENT_FIELD, job_id, exc_info=True)
        return False


def should_send_recovery_notice(job: dict[str, Any]) -> bool:
    """True iff *job* opted into a threshold > 1 and a failure alert was delivered for this streak."""
    return (
        resolve_failure_alert_after(job) > 1
        and bool(job.get(ALERT_SENT_FIELD))
        and int(job.get("failure_streak") or 0) > 0
    )


def recovery_notice(job_name: str, job_id: str, prior_failures: int) -> str:
    """Plain-language "working again" notice sent on recovery after a delivered failure alert."""
    del job_id  # reserved for parity with scheduler_failure_copy helpers
    runs = "1 failed run" if prior_failures <= 1 else f"{prior_failures} consecutive failed runs"
    return f"✅ Cron '{job_name}' is working again (recovered after {runs})."


def maybe_deliver_recovery_notice(
    job: dict[str, Any],
    fence: Any,
    final_response: str,
    *,
    adapters: Any,
    loop: Any,
) -> None:
    """Deliver a recovery notice on the failure lane when an alerted streak heals."""
    if not str(final_response or "").strip() or not should_send_recovery_notice(job):
        return
    if fence.lost():
        return
    from cron import scheduler

    if scheduler._origin_unresolved(job, for_failure=True):
        return
    if scheduler._normalize_deliver_value(
        scheduler._delivery_lane_value(job, for_failure=True)
    ) == "local":
        return

    prior_failures = int(job.get(ALERT_STREAK_FIELD) or job.get("failure_streak") or 1)
    notice = recovery_notice(job.get("name") or job["id"], job["id"], prior_failures)
    execution_id = job.get("execution_id")
    if execution_id and not job.get("no_agent"):
        from cron.delivery_queue import enqueue

        queued_job = {**job, "_recovery_notice": True}
        try:
            with fence.side_effect_fence() as owns_delivery:
                if not owns_delivery:
                    raise scheduler._FireClaimLostDuringSideEffect
                enqueue(f"{execution_id}:recovery", queued_job, notice, for_failure=True)
        except scheduler._FireClaimLostDuringSideEffect:
            raise
        except Exception:
            logger.warning(
                "Recovery notice enqueue failed for job %s", job["id"], exc_info=True,
            )
        return

    try:
        with fence.side_effect_fence() as owns_delivery:
            if not owns_delivery:
                raise scheduler._FireClaimLostDuringSideEffect
            err = scheduler._deliver_result(
                job, notice, adapters=adapters, loop=loop, for_failure=True,
            )
            if err:
                logger.warning("Recovery notice delivery failed for job %s: %s", job["id"], err)
    except scheduler._FireClaimLostDuringSideEffect:
        raise
    except Exception:
        logger.warning(
            "Recovery notice delivery failed for job %s", job["id"], exc_info=True,
        )
