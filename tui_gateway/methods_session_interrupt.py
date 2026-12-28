"""Interrupt / steer / redirect session handlers (``methods_session`` split).

Moved verbatim from ``tui_gateway/methods_session.py`` (file-line ratchet #68779): the
bodies close over server.py globals through ``method_ctx.bind_module`` exactly as before —
``@method`` registration, ``_session_arg`` wrapping and module publication all still run
from the parent's ``register()`` via ``HandlerRegistry``.
"""

import contextlib
import dataclasses
import inspect
import logging
from typing import Any

from .method_ctx import HandlerRegistry, bind_module

logger = logging.getLogger("tui_gateway.server")

_registry = HandlerRegistry()
method = _registry.method

def _resume_wake_after_interrupt() -> None:
    """Re-arm a wake lease held by the interrupt caller or a voice capture.

    ``_wake_resume_if_owner`` no-ops unless that object holds the lease, so an
    in-progress capture owned by someone else is not stolen. Interrupt already
    silenced TTS before it can return an error; this matches that cut. A
    ``not_interrupted`` hosted-task mismatch must not call it.
    """
    with _voice_sid_lock:
        voice_owner = _voice_wake_owner
    seen = []
    for owner in (_caller_transport(), voice_owner):
        if owner is None or any(owner is item for item in seen):
            continue
        seen.append(owner)
        _wake_resume_if_owner(owner)


# ── interrupt / steer / redirect ─────────────────────────────────────
def _note_user_input(session: dict) -> None:
    """Mark the running turn as touched by the user (also covers compute-host turns, whose agent
    flag never reaches this process); popped by the turn's own finally."""
    with session["history_lock"]:
        if session.get("running"):
            session["_turn_user_input"] = True


def _note_turn_pause(session: dict, resume: bool) -> None:
    """``resume``: the caller pauses the running turn and continues it itself, so its completion says ``paused``
    (``prompt_turn._complete_turn_payload``). A plain interrupt (the user's Stop) for the same turn wins. Kept on
    the turn's inflight record (``_pause``; never in ``_inflight_snapshot``): a copy of the record (an accepted
    steer or redirect) carries it, and a mark the turn never consumed cannot reach a later turn."""
    with session["history_lock"]:
        turn = session.get("inflight_turn") if session.get("running") else None
        if isinstance(turn, dict) and not (resume and "_pause" in turn):
            turn["_pause"] = resume


def _recover_unreachable_compute_host_turn(sid: str, session: dict, inflight_at_interrupt) -> None:
    """Stop on a compute host that is gone (broken pipe, respawn exhausted, #82603).

    The failed dial raised before ``_interrupt_session_turn`` purged the queue, and no ``turn.end`` will ever
    clear ``running``, so every later submit would queue forever. Clear the turn only when the supervisor owes
    no completion for it and the inflight dict is still the one this Stop saw (a successor turn keeps its own).
    The probe runs outside ``history_lock``: compute-host calls never run under it.
    """
    try:
        pending = _get_compute_host_supervisor().has_pending_turn(sid)
    except Exception as exc:  # health: allow BLE001 -- an unreadable supervisor is not proof the turn ended; fail closed
        logger.warning("session.interrupt: compute-host pending-turn probe failed for %s: %s", sid, exc)
        pending = True
    with session["history_lock"]:
        session["_turn_cancel_requested"] = True
        session["queued_prompt"] = None
        session.pop("queued_prompts", None)
        session["_queued_prompt_generation"] = int(session.get("_queued_prompt_generation", 0)) + 1
        inflight_now = session.get("inflight_turn")
        if not pending and session.get("running") and inflight_now is not None and inflight_now is inflight_at_interrupt:
            session["running"] = False
            _clear_inflight_turn(session)
    _clear_pending(sid)
    with contextlib.suppress(Exception):
        _announce_cancelled_gateway_approvals(session, "interrupt", session_id=sid)
        from approval.gate import resolve_gateway_approval
        resolve_gateway_approval(session["session_key"], "deny", resolve_all=True)


@method("session.interrupt")
def _(rid, params: dict) -> dict:
    _tts_stream_stop()  # keypress barge-in also silences streaming TTS (voice is process-global)
    resume_wake = True
    try:
        session, err = _sess_nowait(params, rid)
        if err:
            return err
        if expected := _str_param(params, "expected_hosted_task_id"):
            with session["history_lock"]:
                task = session.get("_hosted_room_task")
                if not (session.get("running") and isinstance(task, dict) and task.get("task_id") == expected):
                    resume_wake = False
                    return _ok(rid, {"status": "not_interrupted", "interrupted": False})
        sid = str(params.get("session_id") or "")
        _note_user_input(session)
        _note_turn_pause(session, params.get("resume") is True)
        if _session_uses_compute_host(session):
            with session["history_lock"]:
                inflight_at_interrupt = session.get("inflight_turn")
            try:
                _interrupt_session_turn(sid, session, request_id=f"interrupt-{rid}")
            except Exception as exc:  # health: allow BLE001 -- the bridge raises transport-specific errors unknown here; logged, and Stop recovers the session instead of failing
                logger.warning("session.interrupt: compute-host interrupt failed for %s: %s", sid, exc)
                _recover_unreachable_compute_host_turn(sid, session, inflight_at_interrupt)
            return _ok(rid, {"status": "interrupted", "turn_isolation": True})
        # No agent wait: a turn parked on the deferred build already honors _turn_cancel_requested. Waiting here
        # failed Stop with 5032 once the build failed or outlived 30s (and started a build for a lazy session), so
        # the Desktop, which interrupts before session.close, could not delete such a session (#133262).
        _interrupt_session_turn(sid, session)
        # Retire the crash-recovery marker NOW: until the run thread's finally, a backend exit looks like a crash
        # and session.resume auto-continues the turn the user just stopped (the extra key covers compression
        # rotating session_key mid-turn).
        with session["history_lock"]:
            active_marker_key = str(session.pop("_active_turn_marker_key", "") or "")
        _retire_turn_marker(session, active_marker_key)
        return _ok(rid, {"status": "interrupted"})
    finally:
        if resume_wake:
            try:
                _resume_wake_after_interrupt()
            except Exception:
                logger.debug("session.interrupt wake resume failed", exc_info=True)


_MAX_STEER_TICKET_LEN = 128


def _validate_steer_ticket(raw, verb: str) -> tuple[str | None, str | None]:
    """Validate optional ``params.ticket``; returns ``(ticket, error_message)``."""
    if raw is None:
        return None, None
    if verb != "steer":
        return None, "ticket is only accepted by session.steer"
    if not isinstance(raw, str):
        return None, "ticket must be a non-empty string"
    if not raw or not raw.strip() or raw != raw.strip() or len(raw) > _MAX_STEER_TICKET_LEN:
        return None, f"ticket must be a non-empty string of at most {_MAX_STEER_TICKET_LEN} characters"
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in raw):
        return None, "ticket must not contain control characters"
    return raw, None


def _steer_accepts_ticket(steer_fn) -> bool:
    """Whether ``steer_fn`` accepts a ``ticket`` keyword argument."""
    try:
        sig = inspect.signature(steer_fn)
    except (TypeError, ValueError):
        return False
    for param in sig.parameters.values():
        if param.kind is inspect.Parameter.VAR_KEYWORD:
            return True
        if param.name == "ticket" and param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY
        ):
            return True
    return False


def _call_agent_steer(agent, text: str, *, voice: str | None = None,
                      ticket: str | None = None) -> tuple[bool, str | None]:
    """Invoke ``agent.steer``; returns ``(accepted, forced_settlement_state)``.

    When *ticket* is None the call is byte-identical to the legacy unticketed path. When
    *ticket* is given and ``agent.steer`` does not accept ``ticket``, falls back to unticketed
    delivery with ``forced_settlement_state="unconfirmed"`` so it can never be reported unread.
    """
    kwargs = {"voice": voice} if voice else {}
    if ticket is None:
        return bool(agent.steer(text, **kwargs)), None
    if _steer_accepts_ticket(agent.steer):
        return bool(agent.steer(text, ticket=ticket, **kwargs)), None
    return bool(agent.steer(text, **kwargs)), "unconfirmed"


@dataclasses.dataclass(slots=True)
class _TurnSteerGate:
    """Per-turn admission and settlement state for ticketed ``session.steer`` calls.

    Opened once inside the turn worker after every early exit (so ``message.complete`` is certain
    to follow), tied by object identity to every ticketed steer admitted for that turn, and
    settled at most once. The settled map stays on the gate until reported on a
    ``message.complete`` frame (including an error recovery frame), and each ticket is reported
    at most once.
    """

    open: bool = True
    tickets: dict[str, tuple[Any, str | None]] = dataclasses.field(default_factory=dict)
    settled: dict[str, str] | None = None
    reported: bool = False


def _open_turn_steer_gate(session: dict) -> _TurnSteerGate:
    """Open a fresh per-turn steer gate on *session* under ``history_lock``."""
    gate = _TurnSteerGate()
    with session["history_lock"]:
        session["_turn_steer_gate"] = gate
    return gate


def _purge_agent_steer_ticket(agent, ticket: str) -> None:
    """Best-effort cleanup if ``agent.withdraw_steer`` raised or was missing on an
    ``InterruptControlMixin`` instance: remove the ticket from the local buffer so it cannot
    leak into a later turn, while keeping the reported outcome ``unconfirmed``."""
    from agent.interrupt_control import InterruptControlMixin
    if isinstance(agent, InterruptControlMixin):
        with contextlib.suppress(Exception):
            InterruptControlMixin.withdraw_steer(agent, ticket)


def _settle_one_steer_ticket(agent, ticket: str, forced_state: str | None) -> str:
    """Settle one ticketed steer -> ``'read' | 'unread' | 'unconfirmed'``.

    Follows ``gateway/session_queued_controls.py::steer_transfers``: read ``steer_evidence``
    before ``withdraw_steer`` pops the ticket's fate. Any missing method or exception returns
    ``'unconfirmed'`` and never raises.
    """
    if forced_state is not None:
        return forced_state
    if agent is None:
        return "unconfirmed"
    evidence_fn = getattr(agent, "steer_evidence", None)
    withdraw_fn = getattr(agent, "withdraw_steer", None)
    if not callable(withdraw_fn):
        _purge_agent_steer_ticket(agent, ticket)
        return "unconfirmed"
    evidence = None
    evidence_ok = False
    if callable(evidence_fn):
        try:
            evidence = evidence_fn(ticket)
            evidence_ok = True
        except Exception:  # health: allow BLE001 -- settlement must degrade to unconfirmed, never break message.complete
            logger.debug("steer_evidence(%r) failed", ticket, exc_info=True)
    withdrawn = False
    withdraw_ok = False
    try:
        withdrawn = bool(withdraw_fn(ticket))
        withdraw_ok = True
    except Exception:  # health: allow BLE001 -- settlement must degrade to unconfirmed, never break message.complete
        logger.debug("withdraw_steer(%r) failed", ticket, exc_info=True)
        _purge_agent_steer_ticket(agent, ticket)
    if not (evidence_ok and withdraw_ok):
        return "unconfirmed"
    if evidence == "consumed":
        return "read"
    if evidence is None and withdrawn:
        return "unread"
    return "unconfirmed"


def _settle_turn_steer_gate(session: dict, gate: _TurnSteerGate | None, fallback_agent=None) -> dict[str, str]:
    """Close *gate* under ``history_lock``, settle its tickets at most once, and return the
    settled map until it has been reported on a ``message.complete`` frame. Never raises."""
    if gate is None or gate.reported:
        return {}
    if gate.settled is not None:
        return dict(gate.settled)
    try:
        with session["history_lock"]:
            gate.open = False
            raw_tickets = dict(gate.tickets)
    except Exception:  # health: allow BLE001 -- settlement must never break message.complete
        logger.debug("steer gate snapshot failed", exc_info=True)
        gate.open = False
        raw_tickets = dict(gate.tickets)
    settled: dict[str, str] = {}
    for ticket, entry in raw_tickets.items():
        if isinstance(entry, tuple) and len(entry) == 2:
            agent_ref, forced_state = entry
        else:
            agent_ref, forced_state = fallback_agent, None
        settled[ticket] = _settle_one_steer_ticket(
            agent_ref if agent_ref is not None else fallback_agent, ticket, forced_state,
        )
    gate.settled = settled
    return dict(settled)


def _mark_turn_steer_gate_reported(gate: _TurnSteerGate | None) -> None:
    """Record that *gate*'s settled tickets were emitted on a ``message.complete`` frame."""
    if gate is not None:
        gate.reported = True


def _close_turn_steer_gate(session: dict, gate: _TurnSteerGate | None, fallback_agent=None) -> None:
    """Ensure *gate* is closed, settled, and detached from *session* if still current. Never raises."""
    if gate is None:
        return
    try:
        _settle_turn_steer_gate(session, gate, fallback_agent)
    finally:
        try:
            with session["history_lock"]:
                gate.open = False
                if session.get("_turn_steer_gate") is gate:
                    session.pop("_turn_steer_gate", None)
        except Exception:  # health: allow BLE001 -- teardown must never mask turn completion
            logger.debug("steer gate detach failed", exc_info=True)


def _apply_ticketed_steer(rid, session: dict, text: str, accepted_status: str,
                          voice: str | None, ticket: str, gate: _TurnSteerGate | None) -> dict:
    """Ticketed ``session.steer``: bind to the turn's open *gate* under ``session["history_lock"]``
    so a steer that paused before the lock or raced settlement is either settled in that same turn
    or refused, never leaked into a later turn."""
    with session["history_lock"]:
        if (
            not session.get("running")
            or gate is None
            or session.get("_turn_steer_gate") is not gate
            or not gate.open
        ):
            return _ok(rid, {"status": "rejected", "text": text})  # ty: ignore[unresolved-reference]  # server globals
        agent = session.get("agent")
        if agent is None or not hasattr(agent, "steer"):
            return _ok(rid, {"status": "rejected", "text": text})  # ty: ignore[unresolved-reference]  # server globals
        if ticket in gate.tickets:
            return _err(rid, 4002, f"duplicate steer ticket in current turn: {ticket}")  # ty: ignore[unresolved-reference]  # server globals
        try:
            accepted, forced_state = _call_agent_steer(agent, text, voice=voice, ticket=ticket)
        except Exception as exc:
            logger.debug("steer failed", exc_info=True)
            return _err(rid, 5000, f"steer failed: {exc}")  # ty: ignore[unresolved-reference]  # server globals
        if accepted:
            gate.tickets[ticket] = (agent, forced_state)
            _record_inflight_correction(session, text)  # ty: ignore[unresolved-reference]  # server globals
            _drop_queued_duplicates_of_inflight_user(session)  # ty: ignore[unresolved-reference]  # server globals
            session["last_active"] = time.time()  # ty: ignore[unresolved-reference]  # server globals
    return _ok(rid, {"status": accepted_status if accepted else "rejected", "text": text})  # ty: ignore[unresolved-reference]  # server globals


def _apply_correction(rid, session: dict, verb: str, text: str, accepted_status: str,
                      voice: str | None = None, *, ticket: str | None = None,
                      gate: _TurnSteerGate | None = None) -> dict:
    """``agent.<verb>(text)``; on acceptance record it on the live turn (mid-turn resume rebuilds the bubble)
    and purge queued self-copies so post-turn drain cannot re-fire the old prompt. ``voice``: the client
    heard it said aloud (``params.voice_aside``, agent/voice_turn_route.py)."""
    if verb == "steer" and ticket is not None:
        return _apply_ticketed_steer(rid, session, text, accepted_status, voice, ticket, gate)
    try:
        accepted = getattr(session["agent"], verb)(text, **({"voice": voice} if voice else {}))
    except Exception as exc:
        return _err(rid, 5000, f"{verb} failed: {exc}")
    if accepted:
        with session["history_lock"]:
            _record_inflight_correction(session, text)
            # #84417: steer does not cancel the live original, but a server queue self-copy of that original
            # must still not re-fire after settle (same class as redirect).
            # #84417: purge server-queue self-duplicates of the live original so post-turn drain cannot
            # restart the pre-correction prompt.
            _drop_queued_duplicates_of_inflight_user(session)
            session["last_active"] = time.time()
    return _ok(rid, {"status": accepted_status if accepted else "rejected", "text": text})


def _queue_correction(rid, session: dict, text: str, *, ticket: str | None = None,
                      gate: _TurnSteerGate | None = None) -> dict:
    """Durably queue a correction that cannot reach the live agent yet.

    ``session.steer`` and ``session.redirect`` bypass ``prompt.submit`` on
    their queue fallback. Write the accept-time row with the envelope, just
    like a regular busy submit, so a cold resume or a restart keeps it.
    ``running`` is re-checked under the lock (as ``_handle_busy_submit``
    does): a turn that ended since the caller's check has no drain left to
    run the envelope or re-place its row, so nothing is queued and the reply
    is ``rejected``, which clients send as a normal next prompt.
    """
    with session["history_lock"]:
        if not session.get("running"):
            return _ok(rid, {"status": "rejected", "text": text})
        record_on_gate = False
        if ticket is not None:
            if gate is None and session.get("_manual_compress_active"):
                # Manual /compress has no turn gate or message.complete: keep today's behavior
                # (queued prompt runs next, no steers entry, never unread).
                pass
            elif gate is None or session.get("_turn_steer_gate") is not gate or not gate.open:
                return _ok(rid, {"status": "rejected", "text": text})  # ty: ignore[unresolved-reference]  # server globals
            elif ticket in gate.tickets:
                return _err(rid, 4002, f"duplicate steer ticket in current turn: {ticket}")  # ty: ignore[unresolved-reference]  # server globals
            else:
                record_on_gate = True
        submitted_at = time.time()  # ty: ignore[unresolved-reference]  # server globals
        envelope = _enqueue_prompt(session, text, current_transport() or _stdio_transport)
        if envelope is not None:
            envelope.setdefault("_goal_replies", []).append((submitted_at, text))
            _persist_queued_user_row(session, envelope, display_kind=None)
        if record_on_gate and gate is not None and ticket is not None:
            # Hermes runs the queued prompt itself after the current turn; never report unread.
            gate.tickets[ticket] = (None, "unconfirmed")
        session["last_active"] = time.time()
    return _ok(rid, {"status": "queued", "text": text})


def _correction_method(name: str, verb: str, accepted_status: str, supported, unsupported: str):
    """steer/redirect RPC: ``params.text`` (4002, checked before the session) into a live session;
    ``supported(agent)`` gates 4010."""
    @method(name)
    def _(rid, params: dict) -> dict:
        text = (params.get("text") or "").strip()
        attachments = params.get("attachments")
        if attachments is not None and verb != "steer":
            return _err(rid, 4002, "attachments are only accepted by session.steer")  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
        ticket, ticket_err = _validate_steer_ticket(params.get("ticket"), verb)
        if ticket_err is not None:
            return _err(rid, 4002, ticket_err)  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
        if not text and not attachments:
            return _err(rid, 4002, "text is required")
        from agent.voice_turn_route import voice_aside_mode  # bodies run on server.py's globals
        voice = voice_aside_mode(params.get("voice_aside"))
        session, err = _sess_nowait(params, rid)
        if err:
            return err
        _note_user_input(session)
        gate = None
        if ticket is not None:
            if _session_uses_compute_host(session):  # ty: ignore[unresolved-reference]  # server globals
                # Compute-host turns keep today's behavior: no steers entry, never unread.
                ticket = None
            else:
                with session["history_lock"]:
                    candidate = session.get("_turn_steer_gate")
                    if candidate is not None and candidate.open:
                        gate = candidate
        agent = session.get("agent")
        # Redirect during the turn-build window (running=True, agent None): queue for the next turn instead of
        # a misleading 4010 the client swallows into a lost follow-up.
        if verb == "redirect" and agent is None and session.get("running"):
            return _queue_correction(rid, session, text)
        # Compression in flight: queue instead of steering/redirecting. A correction that
        # reaches the provider mid-compression aborts the compression (explicit_interrupt)
        # — the follow-up kills the turn that would answer it (#61042). Queued here, it
        # drains when compression finishes (the Discord-gateway contract; mirrors the
        # interrupt→queue demotion in gateway/run_busy.py for the channel busy path).
        if _session_compression_in_flight(session):
            return _queue_correction(rid, session, text, ticket=ticket, gate=gate)
        if not supported(agent):
            return _err(rid, 4010, unsupported)
        # An idle agent accepts steer() but only the next turn drains it, spliced after an old tool
        # row (#64578). 'rejected' makes the client queue it as a normal next prompt.
        if verb == "steer" and not session.get("running"):
            return _ok(rid, {"status": "rejected", "text": text})
        if attachments is not None:
            # Same validation and immutable capture as the owner's session.steer (prompt.submit's shape).
            from gateway.session_busy_controls import steer_media_text
            from gateway.session_ingress_media import admit_attachments
            from persistence.core.errors import AuthorityRefusal
            try:
                committed = admit_attachments(attachments)["attachments_v1"]
            except AuthorityRefusal:
                return _err(rid, 4002, "invalid attachments")  # ty: ignore[unresolved-reference]  # method_ctx binds server globals
            delivered = steer_media_text(text, [ref["path"] for ref in committed["media"]], committed["media_types"])
            response = _apply_correction(rid, session, verb, delivered, accepted_status, voice, ticket=ticket, gate=gate)
            if isinstance(response.get("result"), dict):
                response["result"]["text"] = text  # the ack echoes what the client sent
            return response
        return _apply_correction(rid, session, verb, text, accepted_status, voice, ticket=ticket, gate=gate)


# Inject text into the next tool result without interrupting (AIAgent.steer(): no new user turn, no role
# alternation violation).
_correction_method("session.steer", "steer", "queued", lambda agent: hasattr(agent, "steer"),
                   "agent does not support steer")
# Redirect the active model turn while preserving valid work/context.
_correction_method("session.redirect", "redirect", "redirected",
                   lambda agent: getattr(agent, "_supports_active_turn_redirect", False) is True
                   and hasattr(agent, "redirect"), "agent does not support active-turn redirect")


def register(server) -> None:
    """Publish this module's helpers onto ``server`` (rebound to its globals) and install handlers."""
    bind_module(globals(), server, skip=("_",))
