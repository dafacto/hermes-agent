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
import uuid
from typing import Any, Optional

logger = logging.getLogger("cron.scheduler")

FIELD_NAME = "failure_alert_after"
ALERT_STATE_FIELD = "failure_alert_state"
_LEGACY_ALERT_FIELDS = ("failure_alert_sent", "failure_alert_streak")
DEFAULT_FAILURE_ALERT_AFTER = 1
_MAX_PENDING_STREAKS = 8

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


def _get_state(job: dict[str, Any]) -> dict[str, Any]:
    """Shallow copy of *job*'s persisted ``failure_alert_state`` dict (or empty dict)."""
    raw = job.get(ALERT_STATE_FIELD)
    return dict(raw) if isinstance(raw, dict) else {}


def _store_state(job: dict[str, Any], state: dict[str, Any]) -> None:
    """Persist non-empty ``failure_alert_state`` on *job*, or remove it cleanly when empty."""
    for legacy in _LEGACY_ALERT_FIELDS:
        job.pop(legacy, None)
    for list_key in ("healed_pending", "recovery_pending"):
        items = state.get(list_key)
        if not items:
            state.pop(list_key, None)
        else:
            state[list_key] = items[-_MAX_PENDING_STREAKS:]
    if state:
        job[ALERT_STATE_FIELD] = state
    else:
        job.pop(ALERT_STATE_FIELD, None)


def _append_unique_streak(entries: list[dict[str, Any]], streak_id: str, prior_failures: int) -> list[dict[str, Any]]:
    kept = [e for e in entries if isinstance(e, dict) and e.get("streak_id") != streak_id]
    kept.append({"streak_id": streak_id, "prior_failures": max(1, int(prior_failures))})
    return kept[-_MAX_PENDING_STREAKS:]


def active_streak_id(job: dict[str, Any]) -> str:
    """Stable identifier for *job*'s current failing streak (reused across runs until healed)."""
    if int(job.get("failure_streak") or 0) > 0:
        existing = _get_state(job).get("streak_id")
        if existing:
            return str(existing)
    staged = job.get("_active_alert_streak_id")
    if staged:
        return str(staged)
    sid = str(job.get("execution_id") or uuid.uuid4().hex)
    job["_active_alert_streak_id"] = sid
    return sid


def queued_alert_streak_id(job: dict[str, Any], *, for_failure: bool) -> Optional[str]:
    """Durable streak id attached to queued failure alerts for opted-in jobs (None for N=1)."""
    if not for_failure or resolve_failure_alert_after(job) <= 1:
        return None
    return active_streak_id(job)


def recovery_queue_key(job_id: str, streak_id: str) -> str:
    """Idempotent delivery-queue key for a streak's recovery notice."""
    return f"{job_id}:{streak_id}:recovery"


def scheduled_failure_count(job: dict[str, Any]) -> int:
    """Consecutive failed scheduled runs including this run (excluding ``retry_unreachable``
    re-runs). Falls back to ``failure_streak`` when ``failure_alert_state`` is absent."""
    from cron.unreachable_retry import is_retry_run

    state = _get_state(job)
    if int(job.get("failure_streak") or 0) > 0 and "scheduled_failures" in state:
        base = int(state.get("scheduled_failures") or 0)
    else:
        base = int(job.get("failure_streak") or 0)
    return base if is_retry_run(job) else base + 1


def _merge_alert_status(prev: str, incoming: Optional[str]) -> str:
    if incoming == "delivered":
        return "delivered"
    if incoming == "pending":
        return "delivered" if prev == "delivered" else "pending"
    if incoming == "failed":
        return prev if prev in ("delivered", "pending") else "failed"
    return prev


def update_threshold_streak_on_run(
    job: dict[str, Any],
    *,
    success: bool,
    cancelled: bool,
    ladder_rung: bool,
    prior_streak: int,
    failure_alert_status: Optional[str] = None,
    failure_alert_streak_id: Optional[str] = None,
    execution_id: Optional[str] = None,
    recovery_enqueued: bool = True,
) -> None:
    """Advance or clear ``failure_alert_state`` atomically inside ``mark_job_run``.

    Default (threshold-1) jobs never persist ``failure_alert_state``.
    When a new failing streak starts (``prior_streak == 0``), stale active-streak fields are
    replaced cleanly while preserving any pending healed/recovery entries from earlier streaks.
    """
    state = _get_state(job)
    if success:
        active_sid = state.pop("streak_id", None)
        sched_fails = state.pop("scheduled_failures", None)
        alert_status = state.pop("alert_status", None)
        prior = int(sched_fails or prior_streak or 1)
        if prior_streak > 0 and active_sid:
            if alert_status == "pending":
                state["healed_pending"] = _append_unique_streak(
                    list(state.get("healed_pending") or []), str(active_sid), prior,
                )
            elif alert_status == "delivered" and not recovery_enqueued:
                state["recovery_pending"] = _append_unique_streak(
                    list(state.get("recovery_pending") or []), str(active_sid), prior,
                )
        _store_state(job, state)
        return
    if cancelled:
        return
    if resolve_failure_alert_after(job) <= 1:
        for active_key in ("streak_id", "scheduled_failures", "alert_status"):
            state.pop(active_key, None)
        _store_state(job, state)
        return
    if prior_streak == 0:
        sid = failure_alert_streak_id or job.get("_active_alert_streak_id") or execution_id or uuid.uuid4().hex
        base = 0
        prev_status = "none"
    else:
        sid = (
            state.get("streak_id") or failure_alert_streak_id
            or job.get("_active_alert_streak_id") or execution_id or uuid.uuid4().hex
        )
        base = int(state["scheduled_failures"]) if "scheduled_failures" in state else prior_streak
        prev_status = str(state.get("alert_status") or "none")
    state["streak_id"] = str(sid)
    state["scheduled_failures"] = base if ladder_rung else base + 1
    state["alert_status"] = _merge_alert_status(prev_status, failure_alert_status)
    _store_state(job, state)


def should_withhold_failure_alert(
    job: dict[str, Any],
    error: Any,
    *,
    blocked_config: bool = False,
    agent_declared: bool = False,
) -> bool:
    """True when *job*'s failure notice should be withheld.

    Non-transient classes always alert immediately. Otherwise, once a failing streak has a
    pending or delivered alert, subsequent transient failures in the same streak are withheld
    (a retry is permitted only after delivery is confirmed failed); before an alert has been
    sent, failures are withheld until ``scheduled_failure_count(job)`` reaches the threshold.
    """
    threshold = resolve_failure_alert_after(job)
    if threshold <= 1:
        return False
    if immediate_failure_class(
        job, error, blocked_config=blocked_config, agent_declared=agent_declared,
    ) is not None:
        return False
    if int(job.get("failure_streak") or 0) > 0:
        if _get_state(job).get("alert_status") in ("pending", "delivered"):
            return True
    # Delivery runs BEFORE mark_job_run updates streaks; exclude retry_unreachable re-runs.
    return scheduled_failure_count(job) < threshold


def failure_alert_status_for_outcome(
    job: dict[str, Any], delivery_outcome: Optional[str],
) -> Optional[str]:
    """Map a run's ``delivery_outcome`` to a per-streak alert status for opted-in jobs."""
    if resolve_failure_alert_after(job) <= 1:
        return None
    if delivery_outcome == "delivered":
        return "delivered"
    if delivery_outcome == "queued":
        return "pending"
    if delivery_outcome == "failed":
        return "failed"
    return None


def failure_alert_mark_kwargs(job: dict[str, Any], delivery_outcome: Optional[str]) -> dict[str, Any]:
    """Keyword args passed into ``mark_job_run`` for opted-in failure alert state updates."""
    status = failure_alert_status_for_outcome(job, delivery_outcome)
    if status is None:
        return {}
    return {
        "failure_alert_status": status,
        "failure_alert_streak_id": active_streak_id(job),
    }


def _settle_streak_in_job(job: dict[str, Any], streak_id: str, queue_status: str) -> tuple[bool, bool]:
    """Apply terminal queue status for *streak_id* onto *job*. Returns ``(mutated, flush_recovery)``."""
    state = _get_state(job)
    if int(job.get("failure_streak") or 0) > 0 and state.get("streak_id") == streak_id:
        prev = str(state.get("alert_status") or "none")
        if queue_status == "delivered":
            target = "delivered"
        elif queue_status in ("failed", "unknown"):
            target = "delivered" if prev == "delivered" else "failed"
        else:
            target = "delivered" if prev == "delivered" else "none"
        if prev == target:
            return False, False
        state["alert_status"] = target
        _store_state(job, state)
        return True, False

    healed = list(state.get("healed_pending") or [])
    matched = next((e for e in healed if isinstance(e, dict) and e.get("streak_id") == streak_id), None)
    if matched is None:
        return False, False
    state["healed_pending"] = [e for e in healed if not (isinstance(e, dict) and e.get("streak_id") == streak_id)]
    flush_recovery = False
    if queue_status == "delivered":
        state["recovery_pending"] = _append_unique_streak(
            list(state.get("recovery_pending") or []),
            streak_id,
            int(matched.get("prior_failures") or 1),
        )
        flush_recovery = True
    _store_state(job, state)
    return True, flush_recovery


def settle_failure_alert_delivery(job_id: Optional[str], *, streak_id: str, queue_status: str) -> bool:
    """Write a queued failure alert's terminal status back to its streak (active or healed).

    When a delayed alert finishes delivering AFTER its streak already healed, the streak moves
    to ``recovery_pending`` and is enqueued immediately (and retried on later drains/ticks if
    the queue is temporarily unavailable).
    """
    if not job_id or not streak_id:
        return False
    flush_recovery = False
    try:
        from cron.jobs import _with_job, save_jobs

        def apply(jobs, _i, job):
            nonlocal flush_recovery
            mutated, flush_recovery = _settle_streak_in_job(job, streak_id, queue_status)
            if mutated:
                save_jobs(jobs)
            return mutated

        _with_job(str(job_id), apply, False)
    except Exception:
        logger.debug("Failed settling alert streak %s for job %s", streak_id, job_id, exc_info=True)
        return False
    if flush_recovery:
        flush_pending_recoveries(job_id=str(job_id))
    return True


def should_send_recovery_notice(job: dict[str, Any]) -> bool:
    """True iff *job* opted into a threshold > 1 and a failure alert was delivered for this streak."""
    return (
        resolve_failure_alert_after(job) > 1
        and _get_state(job).get("alert_status") == "delivered"
        and int(job.get("failure_streak") or 0) > 0
    )


def recovery_notice(job_name: str, job_id: str, prior_failures: int) -> str:
    """Plain-language "working again" notice sent on recovery after a delivered failure alert."""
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


def maybe_deliver_recovery_notice(
    job: dict[str, Any],
    fence: Any,
    final_response: str,
    *,
    adapters: Any,
    loop: Any,
) -> bool:
    """Deliver a recovery notice on the failure lane when an alerted streak heals.

    Returns False ONLY when a recovery notice was owed and enqueueing/delivering failed
    transiently (so ``mark_job_run`` persists ``recovery_pending`` for retry).
    """
    if not str(final_response or "").strip() or not should_send_recovery_notice(job):
        return True
    if fence.lost() or _recovery_lane_disabled(job):
        return True
    from cron import scheduler

    state = _get_state(job)
    streak_id = str(state.get("streak_id") or job.get("execution_id") or uuid.uuid4().hex)
    prior_failures = int(state.get("scheduled_failures") or job.get("failure_streak") or 1)
    notice = recovery_notice(job.get("name") or job["id"], job["id"], prior_failures)
    if job.get("execution_id") and not job.get("no_agent"):
        from cron.delivery_queue import enqueue

        queued_job = {**job, "_recovery_notice": True}
        try:
            with fence.side_effect_fence() as owns_delivery:
                if not owns_delivery:
                    raise scheduler._FireClaimLostDuringSideEffect
                enqueue(
                    recovery_queue_key(job["id"], streak_id),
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

    try:
        with fence.side_effect_fence() as owns_delivery:
            if not owns_delivery:
                raise scheduler._FireClaimLostDuringSideEffect
            err = scheduler._deliver_result(
                job, notice, adapters=adapters, loop=loop, for_failure=True,
            )
            if err:
                logger.warning("Recovery notice delivery failed for job %s: %s", job["id"], err)
                return False
            return True
    except scheduler._FireClaimLostDuringSideEffect:
        raise
    except Exception:
        logger.warning(
            "Recovery notice delivery failed for job %s", job["id"], exc_info=True,
        )
        return False


def _clear_pending_recovery(job_id: str, streak_id: str) -> None:
    from cron.jobs import _with_job, save_jobs

    def apply(jobs, _i, job):
        state = _get_state(job)
        pending = list(state.get("recovery_pending") or [])
        remaining = [e for e in pending if not (isinstance(e, dict) and e.get("streak_id") == streak_id)]
        if len(remaining) == len(pending):
            return False
        state["recovery_pending"] = remaining
        _store_state(job, state)
        save_jobs(jobs)
        return True

    _with_job(job_id, apply, False)


def _attempt_pending_recovery(
    job: dict[str, Any], entry: dict[str, Any], *, adapters: Any, loop: Any,
) -> bool:
    """Try once to enqueue/send a persisted pending recovery. True iff safe to clear."""
    streak_id = str(entry.get("streak_id") or "")
    if not streak_id or _recovery_lane_disabled(job):
        return True
    prior_failures = int(entry.get("prior_failures") or 1)
    notice = recovery_notice(job.get("name") or job["id"], job["id"], prior_failures)
    if not job.get("no_agent"):
        from cron.delivery_queue import enqueue

        queued_job = {**job, "_recovery_notice": True}
        try:
            enqueue(
                recovery_queue_key(job["id"], streak_id),
                queued_job,
                notice,
                for_failure=True,
            )
            return True
        except Exception:
            logger.warning(
                "Pending recovery enqueue retry failed for job %s", job["id"], exc_info=True,
            )
            return False
    if adapters is None:
        return False
    from cron import scheduler

    try:
        err = scheduler._deliver_result(
            job, notice, adapters=adapters, loop=loop, for_failure=True,
        )
        if err:
            logger.warning("Pending recovery delivery retry failed for job %s: %s", job["id"], err)
            return False
        return True
    except Exception:
        logger.warning(
            "Pending recovery delivery retry failed for job %s", job["id"], exc_info=True,
        )
        return False


def flush_pending_recoveries(
    *, adapters: Any = None, loop: Any = None, job_id: Optional[str] = None,
) -> int:
    """Retry persisted ``recovery_pending`` entries with their idempotent keys until enqueued."""
    try:
        from cron.jobs import _current_cron_store, load_jobs

        jobs_file = _current_cron_store().jobs_file
        if not jobs_file.exists():
            return 0
        if '"recovery_pending"' not in jobs_file.read_text(encoding="utf-8-sig", errors="ignore"):
            return 0
        jobs = load_jobs()
    except Exception:
        logger.debug("Pending recovery scan skipped", exc_info=True)
        return 0

    flushed = 0
    for job in jobs:
        jid = job.get("id")
        if not jid or (job_id is not None and jid != job_id):
            continue
        pending = list(_get_state(job).get("recovery_pending") or [])
        for entry in pending:
            if not isinstance(entry, dict):
                continue
            sid = str(entry.get("streak_id") or "")
            if _attempt_pending_recovery(job, entry, adapters=adapters, loop=loop):
                _clear_pending_recovery(str(jid), sid)
                flushed += 1
    return flushed
