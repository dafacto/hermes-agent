"""Tests for ticketed ``session.steer`` delivery reporting on ``message.complete``."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent import turn_liveness
from agent.context_compressor import _DB_PERSISTED_MARKER
from persistence.conversation.messages import TranscriptRead
from persistence_assembly import open_persistence, profile_scope
from tests.agent.test_run_agent import _mock_response
from tools.registry import registry
from tui_gateway import server

_PROBE_TOOL = "steer_ticket_probe_tool"
_TOOL_HOOKS: list = []


def _probe_handler(_args, **_kw):
    for fn in _TOOL_HOOKS:
        fn()
    return "probe ok"


registry.register(
    name=_PROBE_TOOL,
    toolset="utility",
    schema={"name": _PROBE_TOOL, "description": "probe", "parameters": {"type": "object", "properties": {}}},
    handler=_probe_handler,
    override=True,
)


@pytest.fixture(autouse=True)
def _clean_probe_hooks():
    _TOOL_HOOKS.clear()
    yield
    _TOOL_HOOKS.clear()


def _open_store(home):
    home.mkdir(parents=True, exist_ok=True)
    return open_persistence(profile_scope(home=home), eager=True)


def _transcript_texts(store, session_id: str) -> list[str]:
    return [str(row.content or "") for row in store.messages.read_transcript(session_id, TranscriptRead())]


def _real_agent(store, session_id: str = "steer-ticket-sess"):
    from run_agent import AIAgent

    schema = {
        "type": "function",
        "function": {
            "name": _PROBE_TOOL,
            "description": "probe",
            "parameters": {"type": "object", "properties": {}},
        },
    }
    with (
        patch("tools.schemas.get_tool_definitions", return_value=[schema]),
        patch("tools.schemas.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890",
            base_url="https://openrouter.ai/api/v1",
            quiet_mode=True,
            skip_context_files=True,
            skip_memory=True,
            persistence=store,
            session_id=session_id,
        )
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    return agent


def _make_session(agent, *, sid: str = "sid-ticket", session_key: str = "steer-ticket-sess",
                  running: bool = False, **extra) -> dict:
    return {
        "agent": agent,
        "session_key": session_key,
        "history": [],
        "history_lock": threading.Lock(),
        "history_version": 0,
        "inflight_turn": None,
        "running": running,
        "transport": None,
        "attached_images": [],
        "attached_media": [],
        "cols": 80,
        "cwd": ".",
        "created_at": 0.0,
        "last_active": 0.0,
        **extra,
    }


def _patch_lightweight_gateway(monkeypatch, emitted: list[tuple[str, str, dict | None]]) -> None:
    """Stub non-steer gateway side effects while exercising the real prompt_turn + steer stack."""

    def _capture_emit(event: str, sid: str, payload: dict | None = None) -> bool:
        from tui_gateway.contracts import registry as contract_registry

        contract_registry.check_payload(event, payload)
        emitted.append((event, sid, dict(payload) if isinstance(payload, dict) else payload))
        return True

    monkeypatch.setattr(server, "_emit", _capture_emit)
    monkeypatch.setattr(server, "_ensure_session_db_row", lambda _s: True)
    monkeypatch.setattr(server, "_ensure_active_session_slot", lambda _sid, _s: None)
    monkeypatch.setattr(server, "_record_turn_marker", lambda *a, **k: "")
    monkeypatch.setattr(server, "_retire_turn_marker", lambda *a, **k: None)
    monkeypatch.setattr(server, "_wire_callbacks", lambda _sid: None)
    monkeypatch.setattr(server, "_apply_pending_model_switch", lambda *a, **k: None)
    monkeypatch.setattr(server, "_sync_agent_model_with_config", lambda *a, **k: None)
    monkeypatch.setattr(server, "_sync_agent_compression_with_config", lambda *a, **k: None)
    monkeypatch.setattr(server, "_sync_agent_fallback_with_config", lambda *a, **k: None)
    monkeypatch.setattr(server, "_sync_bot_capabilities", lambda *a, **k: None)
    monkeypatch.setattr(server, "_adopt_out_of_band_turns", lambda _s: None)
    monkeypatch.setattr(server, "_stage_first_contact_onboarding_note", lambda *a, **k: None)
    monkeypatch.setattr(server, "_stage_onboarding_turn_note", lambda *a, **k: None)
    monkeypatch.setattr(server, "_register_session_cwd", lambda _s: None)
    monkeypatch.setattr(server, "_start_turn_voice", lambda: (None, False))
    monkeypatch.setattr(server, "_start_usage_ticker", lambda _sid, _agent: (threading.Event(), SimpleNamespace(join=lambda: None)))
    monkeypatch.setattr(server, "_sync_session_key_after_compress", lambda *a, **k: None)
    monkeypatch.setattr(server, "_after_complete_turn", lambda *a, **k: None)
    monkeypatch.setattr(server, "_goal_followup_after_turn", lambda *a, **k: None)
    monkeypatch.setattr(server, "_publish_session_control_snapshot", lambda *a, **k: None)
    monkeypatch.setattr(server, "_emit_settled_session_info", lambda *a, **k: None)
    monkeypatch.setattr(server, "_post_turn_housekeeping", lambda *a, **k: None)
    monkeypatch.setattr(server, "_reopen_routed_session_row", lambda *a, **k: None)
    monkeypatch.setattr(server, "_is_bot_mode_session", lambda _s: False)
    monkeypatch.setattr(server, "_load_interim_assistant_messages", lambda: False)
    monkeypatch.setattr(server, "_adopt_submit_user_row", lambda *a, **k: None)
    monkeypatch.setattr(server, "_persist_queued_user_row", lambda *a, **k: None)
    monkeypatch.setattr(server, "_replace_batch_user_rows", lambda *a, **k: None)
    monkeypatch.setattr(server, "_replace_queued_user_row_for_turn", lambda *a, **k: None)
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda _s: False)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda _s, _cfg=None: False)
    monkeypatch.setattr(server, "_notif_take_for_turn", lambda _sid, _s: (None, None))
    monkeypatch.setattr(server, "_session_turn_admission", lambda _s: _admitted_lock(_s))
    monkeypatch.setattr(server, "_start_session_work", _run_in_thread)


def _admitted_lock(session: dict):
    import contextlib

    @contextlib.contextmanager
    def _cm():
        with session["history_lock"]:
            yield True

    return _cm()


def _run_in_thread(fn, *, name: str, session: dict):
    thread = threading.Thread(target=fn, name=name, daemon=True)
    session["_test_threads"] = [*(session.get("_test_threads") or []), thread]
    thread.start()
    return thread


def _join_all_threads(session: dict) -> None:
    seen: set[int] = set()
    while True:
        candidates = list(session.get("_test_threads") or [])
        if (rt := session.get("_run_thread")) is not None and rt is not threading.current_thread():
            candidates.append(rt)
        pending = [t for t in candidates if id(t) not in seen]
        if not pending:
            break
        for thread in pending:
            seen.add(id(thread))
            thread.join(timeout=10.0)
            assert not thread.is_alive(), f"turn thread {thread.name} did not finish"


def _completes(emitted: list[tuple[str, str, dict | None]]) -> list[dict]:
    return [payload for event, _sid, payload in emitted if event == "message.complete" and isinstance(payload, dict)]


def _start_turn(sid: str, session: dict, text: str) -> None:
    with session["history_lock"]:
        session["running"] = True
        session["_turn_cancel_requested"] = False
    assert server._run_prompt_submit("r-prompt", sid, session, text) is True


def _steer_rpc(sid: str, text: str, *, ticket=None, rid: str = "r-steer") -> dict:
    params: dict = {"session_id": sid, "text": text}
    if ticket is not None:
        params["ticket"] = ticket
    return server.handle_request({"id": rid, "method": "session.steer", "params": params})


def _submit_rpc(sid: str, text: str, *, rid: str = "r-submit", **extra) -> dict:
    return server.handle_request({"id": rid, "method": "prompt.submit", "params": {"session_id": sid, "text": text, **extra}})


def _interrupt_rpc(sid: str, *, rid: str = "r-stop") -> dict:
    return server.handle_request({"id": rid, "method": "session.interrupt", "params": {"session_id": sid}})


def _patch_real_submit_rpc(monkeypatch) -> None:
    """Allow real ``prompt.submit`` RPC calls to run without touching global config or live storage."""
    monkeypatch.setattr(server, "_require_transcript_owner", lambda _s: None)
    monkeypatch.setattr(server, "_persist_session_row_for_submit", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_load_dashboard_process_isolation_config", dict)
    monkeypatch.setattr(server, "_start_agent_build", lambda *_a, **_k: None)
    monkeypatch.setattr(server, "_restart_completed_failed_agent_build", lambda *_a, **_k: False)
    monkeypatch.setattr(server, "_tts_stream_stop", lambda: None)
    monkeypatch.setattr(server, "_resume_wake_after_interrupt", lambda: None)
    monkeypatch.setattr(server, "_clear_pending", lambda _sid: None)
    monkeypatch.setattr(server, "_announce_cancelled_gateway_approvals", lambda *_a, **_k: None)


# ── Ticket validation, reuse, and ticketless compatibility ───────────────


@pytest.mark.parametrize(
    "bad_ticket",
    ["", "   ", " lead", "trail ", "a" * 129, "bad\nline", "bad\x00nul", 123, True, ["t"]],
)
def test_steer_ticket_validation_rejects_bad_values(monkeypatch, bad_ticket):
    seen = []
    agent = SimpleNamespace(steer=lambda text, **kw: seen.append((text, kw)) or True)
    session = _make_session(agent, running=True)
    monkeypatch.setitem(server._sessions, "sid-val", session)

    resp = server.handle_request(
        {
            "id": "r1",
            "method": "session.steer",
            "params": {"session_id": "sid-val", "text": "hello", "ticket": bad_ticket},
        }
    )

    assert resp["error"]["code"] == 4002
    assert seen == []


def test_redirect_rejects_ticket_with_4002(monkeypatch):
    seen = []
    agent = SimpleNamespace(_supports_active_turn_redirect=True, redirect=lambda text, **kw: seen.append(text) or True)
    session = _make_session(agent, running=True)
    monkeypatch.setitem(server._sessions, "sid-redir", session)

    resp = server.handle_request(
        {
            "id": "r1",
            "method": "session.redirect",
            "params": {"session_id": "sid-redir", "text": "hello", "ticket": "t-1"},
        }
    )

    assert resp["error"]["code"] == 4002
    assert seen == []


def test_duplicate_ticket_in_same_turn_rejected_and_preserves_first_state(monkeypatch, tmp_path):
    """Reusing a ticket in the same turn returns 4002 so a second send can never corrupt the first
    ticket's fate into a false ``unread``; the same ticket may be used again in a later turn."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    db = _open_store(tmp_path)
    agent = _real_agent(db)
    session = _make_session(agent)
    monkeypatch.setitem(server._sessions, "sid-dup", session)

    calls: list[list[str]] = []
    dup_resp_holder: list[dict] = []

    def model_call(api_kwargs):
        calls.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE_TOOL, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        if len(calls) == 2:
            # First steer ("dup-1") was already drained and dispatched in this request; reusing "dup-1"
            # now must be rejected with 4002 rather than buffering a second copy under the same ticket.
            dup_resp_holder.append(_steer_rpc("sid-dup", "second with same ticket", ticket="dup-1", rid="r-dup"))
            return _mock_response(content="answered first", finish_reason="stop")
        return _mock_response(content="second turn ok", finish_reason="stop")

    _TOOL_HOOKS.append(lambda: assert_queued(_steer_rpc("sid-dup", "FIRST-TEXT", ticket="dup-1", rid="r-first")))
    agent._interruptible_api_call = model_call
    try:
        _start_turn("sid-dup", session, "turn one")
        _join_all_threads(session)

        assert dup_resp_holder and dup_resp_holder[0]["error"]["code"] == 4002
        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["steers"] == {"dup-1": "read"}
        assert agent._pending_steer is None

        # A later turn can reuse the same ticket cleanly.
        _TOOL_HOOKS.clear()
        emitted.clear()

        def turn2_model(api_kwargs):
            assert_queued(_steer_rpc("sid-dup", "LATE-TURN-2", ticket="dup-1", rid="r-t2"))
            return _mock_response(content="turn two done", finish_reason="stop")

        agent._interruptible_api_call = turn2_model
        _start_turn("sid-dup", session, "turn two")
        _join_all_threads(session)

        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["steers"] == {"dup-1": "unread"}
    finally:
        db.close()


def assert_queued(resp: dict) -> None:
    assert resp.get("result", {}).get("status") == "queued", resp


def test_ticketless_steer_omits_steers_field(monkeypatch, tmp_path):
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    db = _open_store(tmp_path)
    agent = _real_agent(db)
    session = _make_session(agent)
    monkeypatch.setitem(server._sessions, "sid-noticket", session)

    calls: list[list[str]] = []

    def model_call(api_kwargs):
        calls.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE_TOOL, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        return _mock_response(content="done", finish_reason="stop")

    _TOOL_HOOKS.append(lambda: assert_queued(_steer_rpc("sid-noticket", "plain steer")))
    agent._interruptible_api_call = model_call
    try:
        _start_turn("sid-noticket", session, "start")
        _join_all_threads(session)
        completes = _completes(emitted)
        assert len(completes) == 1
        assert "steers" not in completes[0]
        assert any("plain steer" in c for c in calls[1])
    finally:
        db.close()


# ── Must hold #1 & #2: settle on normal end, Stop, and error; no leak; no auto-run ──


def test_normal_end_settles_read_and_unread_without_leaking_or_autorunning(monkeypatch, tmp_path):
    """Must hold #1 (normal end, no leak into later turn) & #2 (buffered ticketed steer is
    reported unread and NOT auto-run by Hermes)."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    db = _open_store(tmp_path)
    agent = _real_agent(db)
    session = _make_session(agent)
    monkeypatch.setitem(server._sessions, "sid-norm", session)

    calls: list[list[str]] = []

    def model_call(api_kwargs):
        calls.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE_TOOL, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        if len(calls) == 2:
            # Steer arriving during the final response stays buffered until turn end.
            assert_queued(_steer_rpc("sid-norm", "UNREAD-LATE-STEER", ticket="t-late", rid="r-late"))
            return _mock_response(content="done turn 1", finish_reason="stop")
        return _mock_response(content="done turn 2", finish_reason="stop")

    _TOOL_HOOKS.append(lambda: assert_queued(_steer_rpc("sid-norm", "READ-TOOL-STEER", ticket="t-read", rid="r-read")))
    agent._interruptible_api_call = model_call
    try:
        _start_turn("sid-norm", session, "first prompt")
        _join_all_threads(session)

        # Exactly 2 model calls (Hermes did NOT auto-run UNREAD-LATE-STEER as a follow-up turn).
        assert len(calls) == 2
        assert any("READ-TOOL-STEER" in c for c in calls[1])
        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["status"] == "complete"
        assert completes[0]["steers"] == {"t-read": "read", "t-late": "unread"}
        assert agent._pending_steer is None
        assert session.get("queued_prompt") is None
        assert turn_liveness.reconcile_steer_tickets(agent) == {}

        # A subsequent turn must never see UNREAD-LATE-STEER and has no steers field.
        _TOOL_HOOKS.clear()
        emitted.clear()
        _start_turn("sid-norm", session, "second prompt")
        _join_all_threads(session)

        assert len(calls) == 3
        assert not any("UNREAD-LATE-STEER" in c for c in calls[2])
        completes = _completes(emitted)
        assert len(completes) == 1
        assert "steers" not in completes[0]
    finally:
        db.close()


def test_stop_settles_buffered_ticket_as_unread_and_does_not_leak(monkeypatch, tmp_path):
    """Must hold #1 (Stop): buffered ticketed steer settles unread and never leaks to a later turn."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    db = _open_store(tmp_path)
    agent = _real_agent(db)
    session = _make_session(agent)
    monkeypatch.setitem(server._sessions, "sid-stop", session)

    calls: list[list[str]] = []

    def model_call(api_kwargs):
        calls.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            assert_queued(_steer_rpc("sid-stop", "STOP-BUFFERED", ticket="t-stop", rid="r-s"))
            agent.hard_interrupt()
            raise InterruptedError("user pressed stop")
        return _mock_response(content="next turn ok", finish_reason="stop")

    agent._interruptible_api_call = model_call
    try:
        _start_turn("sid-stop", session, "prompt 1")
        _join_all_threads(session)

        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["status"] == "interrupted"
        assert completes[0]["steers"] == {"t-stop": "unread"}
        assert agent._pending_steer is None
        assert turn_liveness.reconcile_steer_tickets(agent) == {}

        # Next turn does not see STOP-BUFFERED.
        emitted.clear()
        _start_turn("sid-stop", session, "prompt 2")
        _join_all_threads(session)
        assert len(calls) == 2
        assert not any("STOP-BUFFERED" in c for c in calls[1])
        assert "steers" not in _completes(emitted)[0]
    finally:
        db.close()


def test_error_paths_settle_buffered_and_staged_tickets_without_leak(monkeypatch, tmp_path):
    """Must hold #1 (error): both an unhandled exception from run_conversation and a returned error
    result settle every ticket and leave nothing behind on the agent."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    monkeypatch.setattr(server, "_CRASH_LOG", str(tmp_path / "crash.log"))
    db = _open_store(tmp_path)
    agent = _real_agent(db)
    session = _make_session(agent)
    monkeypatch.setitem(server._sessions, "sid-err", session)

    try:
        # (a) Unhandled exception with one buffered ticket and one already-drained staged ticket.
        def exploding_run(_msg, **_kw):
            from agent.voice_turn_route import spoken_steer_row

            assert_queued(_steer_rpc("sid-err", "STAGED-BEFORE-CRASH", ticket="t-staged", rid="r-1"))
            drained = agent._drain_pending_steer()
            assert drained == "STAGED-BEFORE-CRASH"
            spoken_steer_row(agent, drained)
            assert_queued(_steer_rpc("sid-err", "BUFFERED-BEFORE-CRASH", ticket="t-buf", rid="r-2"))
            raise RuntimeError("unexpected crash")

        monkeypatch.setattr(agent, "run_conversation", exploding_run)
        _start_turn("sid-err", session, "prompt crash")
        _join_all_threads(session)

        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["status"] == "error"
        assert completes[0]["steers"] == {"t-staged": "unconfirmed", "t-buf": "unread"}
        assert agent._pending_steer is None
        assert turn_liveness.reconcile_steer_tickets(agent) == {}

        # (b) Returned error result with buffered ticket.
        emitted.clear()

        def error_result_run(_msg, **_kw):
            assert_queued(_steer_rpc("sid-err", "BUFFERED-ON-ERR-RESULT", ticket="t-ret", rid="r-3"))
            return {"final_response": "", "messages": [], "error": "provider failed", "failed": True}

        monkeypatch.setattr(agent, "run_conversation", error_result_run)
        _start_turn("sid-err", session, "prompt err result")
        _join_all_threads(session)

        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["status"] == "error"
        assert completes[0]["steers"] == {"t-ret": "unread"}
        assert agent._pending_steer is None
        assert turn_liveness.reconcile_steer_tickets(agent) == {}
    finally:
        db.close()


# ── Must hold #3: _queue_correction during compression ───────────────────


def test_queue_correction_during_compression_reports_unconfirmed_and_runs_followup(monkeypatch, tmp_path):
    """Must hold #3: a ticketed steer demoted to ``_queue_correction`` while compressing is run by
    Hermes as the next turn, so the current turn's ``message.complete`` reports ``unconfirmed``
    (never ``unread``) and Hermes runs that text itself."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    db = _open_store(tmp_path)
    agent = _real_agent(db)
    session = _make_session(agent)
    monkeypatch.setitem(server._sessions, "sid-comp", session)

    compressing = {"active": True}
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda _s: compressing["active"])

    prompts_seen: list[str] = []
    dup_resp_holder: list[dict] = []

    def fake_run(msg, **_kw):
        prompts_seen.append(str(msg))
        if len(prompts_seen) == 1:
            assert_queued(_steer_rpc("sid-comp", "FOLLOWUP-AFTER-COMPRESS", ticket="t-comp", rid="r-c1"))
            dup_resp_holder.append(_steer_rpc("sid-comp", "DUP-COMP", ticket="t-comp", rid="r-c2"))
            compressing["active"] = False
            return {"final_response": "turn 1 reply", "messages": [{"role": "user", "content": str(msg)}, {"role": "assistant", "content": "turn 1 reply"}]}
        return {"final_response": "turn 2 reply", "messages": [{"role": "user", "content": str(msg)}, {"role": "assistant", "content": "turn 2 reply"}]}

    monkeypatch.setattr(agent, "run_conversation", fake_run)
    try:
        _start_turn("sid-comp", session, "original turn")
        _join_all_threads(session)

        assert dup_resp_holder and dup_resp_holder[0]["error"]["code"] == 4002
        assert prompts_seen == ["original turn", "FOLLOWUP-AFTER-COMPRESS"]
        completes = _completes(emitted)
        assert len(completes) == 2
        assert completes[0]["steers"] == {"t-comp": "unconfirmed"}
        assert "steers" not in completes[1]
    finally:
        db.close()


# ── Must hold #4: Stop during tool call, Stop before next model request, persisted row ──


def test_stop_during_tool_call_after_drain_reports_unread_and_removes_unpersisted_row(monkeypatch, tmp_path):
    """Must hold #4 (part 1): Stop during a tool call leaves the steer drained into messages after
    the tool batch but never sent or persisted -> ``unread`` and absent from transcript."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-tool-stop")
    session = _make_session(agent, session_key="sess-tool-stop")
    monkeypatch.setitem(server._sessions, "sid-tstop", session)

    calls: list[list[str]] = []

    def model_call(api_kwargs):
        calls.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE_TOOL, arguments="{}"))
        return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])

    _TOOL_HOOKS.append(lambda: assert_queued(_steer_rpc("sid-tstop", "DRAINED-NOT-SENT", ticket="t-tool", rid="r-t1")))
    _TOOL_HOOKS.append(lambda: agent.hard_interrupt())
    agent._interruptible_api_call = model_call
    try:
        _start_turn("sid-tstop", session, "run tool")
        _join_all_threads(session)

        assert len(calls) == 1
        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["status"] == "interrupted"
        assert completes[0]["steers"] == {"t-tool": "unread"}
        transcript = _transcript_texts(db, "sess-tool-stop")
        assert not any("DRAINED-NOT-SENT" in text for text in transcript)
        assert agent._pending_steer is None
        assert turn_liveness.reconcile_steer_tickets(agent) == {}
    finally:
        db.close()


def test_stop_before_next_request_persisted_row_and_dispatched_request_report_unconfirmed(monkeypatch, tmp_path):
    """Must hold #4 (parts 2 & 3):
    - Stop just before the next model request (after drain, before dispatch, unpersisted) -> ``unread``.
    - If the drained row was already persisted to the transcript before Stop -> ``unconfirmed`` (never ``unread``).
    - Stop after the next model request was dispatched (no response yet) -> ``unconfirmed``."""
    # Case A: Stop just before the next model request during preflight (steer drained at tool tail,
    # unpersisted, undispatched) -> unread.
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    db_a = _open_store(tmp_path / "case_a")
    agent_a = _real_agent(db_a, session_id="sess-pre-a")
    session_a = _make_session(agent_a, session_key="sess-pre-a")
    monkeypatch.setitem(server._sessions, "sid-pre-a", session_a)

    from agent.turn_interrupt_exit import abort_turn_on_interrupt
    from agent.voice_turn_route import spoken_steer_row

    def run_stop_before_dispatch(_msg, **_kw):
        assert_queued(_steer_rpc("sid-pre-a", "BEFORE-DISPATCH", ticket="t-pre", rid="r-pre"))
        drained = agent_a._drain_pending_steer()
        row = spoken_steer_row(agent_a, drained)
        messages = [{"role": "user", "content": "start"}, row]
        agent_a.hard_interrupt()
        return abort_turn_on_interrupt(
            agent_a, messages, [], 1, abort_message="stopped", interrupt_text="interrupted",
        )

    monkeypatch.setattr(agent_a, "run_conversation", run_stop_before_dispatch)
    try:
        _start_turn("sid-pre-a", session_a, "start")
        _join_all_threads(session_a)
        assert _completes(emitted)[0]["steers"] == {"t-pre": "unread"}
        transcript_a = _transcript_texts(db_a, "sess-pre-a")
        assert not any("BEFORE-DISPATCH" in text for text in transcript_a)
    finally:
        db_a.close()

    # Case B: Same pre-dispatch Stop, except the steer row is ALREADY persisted to the transcript ->
    # take_back_undispatched_steers refuses to remove it, so it must report unconfirmed (not unread).
    emitted.clear()
    db_b = _open_store(tmp_path / "case_b")
    agent_b = _real_agent(db_b, session_id="sess-pre-b")
    session_b = _make_session(agent_b, session_key="sess-pre-b")
    monkeypatch.setitem(server._sessions, "sid-pre-b", session_b)

    def run_stop_after_row_persisted(_msg, **_kw):
        assert_queued(_steer_rpc("sid-pre-b", "ALREADY-PERSISTED", ticket="t-persisted", rid="r-pers"))
        drained = agent_b._drain_pending_steer()
        row = spoken_steer_row(agent_b, drained)
        row[_DB_PERSISTED_MARKER] = True  # simulates a row already saved to the durable transcript
        messages = [{"role": "user", "content": "start"}, row]
        agent_b.hard_interrupt()
        return abort_turn_on_interrupt(
            agent_b, messages, [], 1, abort_message="stopped", interrupt_text="interrupted",
        )

    monkeypatch.setattr(agent_b, "run_conversation", run_stop_after_row_persisted)
    try:
        _start_turn("sid-pre-b", session_b, "start")
        _join_all_threads(session_b)
        assert _completes(emitted)[0]["steers"] == {"t-persisted": "unconfirmed"}
    finally:
        db_b.close()

    # Case C: Stop after the second model request carrying the steer was dispatched -> unconfirmed.
    emitted.clear()
    db_c = _open_store(tmp_path / "case_c")
    agent_c = _real_agent(db_c, session_id="sess-pre-c")
    session_c = _make_session(agent_c, session_key="sess-pre-c")
    monkeypatch.setitem(server._sessions, "sid-pre-c", session_c)

    calls_c: list[list[str]] = []

    def model_call_c(api_kwargs):
        calls_c.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        if len(calls_c) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE_TOOL, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        agent_c.hard_interrupt()
        raise InterruptedError("stopped mid second request")

    _TOOL_HOOKS.append(lambda: assert_queued(_steer_rpc("sid-pre-c", "SENT-IN-FLIGHT", ticket="t-sent", rid="r-sent")))
    agent_c._interruptible_api_call = model_call_c
    try:
        _start_turn("sid-pre-c", session_c, "start")
        _join_all_threads(session_c)
        assert len(calls_c) == 2
        assert any("SENT-IN-FLIGHT" in c for c in calls_c[1])
        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["status"] == "interrupted"
        assert completes[0]["steers"] == {"t-sent": "unconfirmed"}
    finally:
        db_c.close()


# ── Must hold #5: missing/raising agent methods report unconfirmed and never break complete ──


@pytest.mark.parametrize(
    "case",
    [
        "legacy_steer_no_ticket_param",
        "missing_withdraw_steer",
        "missing_steer_evidence",
        "steer_evidence_raises",
        "withdraw_steer_raises",
        "unknown_evidence",
    ],
)
def test_missing_or_raising_agent_methods_report_unconfirmed_safely(monkeypatch, case):
    """Must hold #5: any missing method, exception, or unknown evidence degrades to ``unconfirmed``
    and never breaks ``message.complete`` (and still calls ``withdraw_steer`` when available)."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    withdrawn_tickets: list[str] = []

    class _StubAgent:
        session_id = "stub-sess"
        model = "test-model"
        provider = "test"
        base_url = ""
        api_mode = "chat_completions"
        context_compressor = None

        def clear_interrupt(self):
            pass

        def run_conversation(self, _msg, **_kw):
            assert_queued(_steer_rpc("sid-unc", "steer text", ticket="t-unc", rid="r-unc"))
            return {"final_response": "reply ok", "messages": [{"role": "assistant", "content": "reply ok"}]}

    def _setup_legacy(a):
        a.steer = lambda text: True

    def _setup_missing_withdraw(a):
        a.steer = lambda text, *, ticket=None: True
        a.steer_evidence = lambda _ticket: None

    def _setup_missing_evidence(a):
        a.steer = lambda text, *, ticket=None: True
        a.withdraw_steer = lambda ticket: withdrawn_tickets.append(ticket) or True

    def _setup_evidence_raises(a):
        a.steer = lambda text, *, ticket=None: True
        a.steer_evidence = lambda _ticket: (_ for _ in ()).throw(RuntimeError("evidence boom"))
        a.withdraw_steer = lambda ticket: withdrawn_tickets.append(ticket) or True

    def _setup_withdraw_raises(a):
        a.steer = lambda text, *, ticket=None: True
        a.steer_evidence = lambda _ticket: "consumed"
        a.withdraw_steer = lambda _ticket: (_ for _ in ()).throw(RuntimeError("withdraw boom"))

    def _setup_unknown_evidence(a):
        a.steer = lambda text, *, ticket=None: True
        a.steer_evidence = lambda _ticket: "unknown"
        a.withdraw_steer = lambda ticket: withdrawn_tickets.append(ticket) or False

    agent = _StubAgent()
    {
        "legacy_steer_no_ticket_param": _setup_legacy,
        "missing_withdraw_steer": _setup_missing_withdraw,
        "missing_steer_evidence": _setup_missing_evidence,
        "steer_evidence_raises": _setup_evidence_raises,
        "withdraw_steer_raises": _setup_withdraw_raises,
        "unknown_evidence": _setup_unknown_evidence,
    }[case](agent)

    session = _make_session(agent, session_key="stub-sess")
    monkeypatch.setitem(server._sessions, "sid-unc", session)

    _start_turn("sid-unc", session, "hello")
    _join_all_threads(session)

    completes = _completes(emitted)
    assert len(completes) == 1
    assert completes[0]["status"] == "complete"
    assert completes[0]["text"] == "reply ok"
    assert completes[0]["steers"] == {"t-unc": "unconfirmed"}
    if case in ("missing_steer_evidence", "steer_evidence_raises", "unknown_evidence"):
        assert withdrawn_tickets == ["t-unc"]


# ── Must hold #6: mixed ticketed and ticketless steers in one turn ───────


def test_mixed_ticketed_and_ticketless_steers_preserve_ticketless_followup(monkeypatch, tmp_path):
    """Must hold #6: in a turn with both ticketed and ticketless buffered steers at normal end,
    the ticketed one is settled ``unread`` and withdrawn while the ticketless one still becomes
    the next user turn as today."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-mix")
    session = _make_session(agent, session_key="sess-mix")
    monkeypatch.setitem(server._sessions, "sid-mix", session)

    calls: list[list[str]] = []

    def model_call(api_kwargs):
        calls.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            assert_queued(_steer_rpc("sid-mix", "TICKETED-UNREAD", ticket="t-mix", rid="r-m1"))
            assert_queued(_steer_rpc("sid-mix", "TICKETLESS-FOLLOWUP", rid="r-m2"))
            return _mock_response(content="turn 1 done", finish_reason="stop")
        return _mock_response(content="turn 2 done", finish_reason="stop")

    agent._interruptible_api_call = model_call
    try:
        _start_turn("sid-mix", session, "turn 1 prompt")
        _join_all_threads(session)

        assert len(calls) == 2
        assert any("TICKETLESS-FOLLOWUP" in c for c in calls[1])
        assert not any("TICKETED-UNREAD" in c for c in calls[1])
        completes = _completes(emitted)
        assert len(completes) == 2
        assert completes[0]["steers"] == {"t-mix": "unread"}
        assert "steers" not in completes[1]
        assert agent._pending_steer is None
    finally:
        db.close()


# ── Must hold #7: two threads racing steer vs turn settlement ────────────


def test_two_threads_steer_racing_settlement_is_settled_or_refused_never_leaked(monkeypatch, tmp_path):
    """Must hold #7: a steer arriving on a second thread while the turn thread is settling must
    either be settled in that turn's ``message.complete`` or refused (``rejected``). It must never
    be lost or left buffered to leak into a later turn with its ticket unreported."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-race")
    session = _make_session(agent, session_key="sess-race")
    monkeypatch.setitem(server._sessions, "sid-race", session)

    # Deterministic check 1: steer arrives AFTER run_conversation returned, right inside
    # _absorb_turn_result (before _settle_turn_steer_tickets closes admission) -> settled in turn!
    real_absorb = server._absorb_turn_result
    race_replies: list[dict] = []

    def absorb_with_late_steer(*args, **kwargs):
        out = real_absorb(*args, **kwargs)
        if not race_replies:
            race_replies.append(_steer_rpc("sid-race", "LATE-PRE-SETTLE", ticket="t-pre-settle", rid="r-ps"))
        return out

    monkeypatch.setattr(server, "_absorb_turn_result", absorb_with_late_steer)
    agent._interruptible_api_call = lambda _kw: _mock_response(content="ok", finish_reason="stop")
    try:
        _start_turn("sid-race", session, "turn A")
        _join_all_threads(session)

        assert race_replies[0]["result"]["status"] == "queued"
        assert _completes(emitted)[0]["steers"] == {"t-pre-settle": "unread"}
        assert agent._pending_steer is None
        assert turn_liveness.reconcile_steer_tickets(agent) == {}

        # Deterministic check 2: steer arrives AFTER _complete_turn_payload settled steers and BEFORE
        # finally sets running = False -> refused (rejected), not buffered!
        monkeypatch.setattr(server, "_absorb_turn_result", real_absorb)
        emitted.clear()
        post_settle_replies: list[dict] = []
        orig_emit = server._emit

        def emit_and_race(event: str, sid: str, payload: dict | None = None) -> bool:
            ok = orig_emit(event, sid, payload)
            if event == "message.complete" and not post_settle_replies:
                post_settle_replies.append(_steer_rpc("sid-race", "TOO-LATE", ticket="t-post-settle", rid="r-post"))
            return ok

        monkeypatch.setattr(server, "_emit", emit_and_race)
        _start_turn("sid-race", session, "turn B")
        _join_all_threads(session)

        assert post_settle_replies[0]["result"]["status"] == "rejected"
        assert "steers" not in _completes(emitted)[0]
        assert agent._pending_steer is None

        # Multi-iteration concurrent 2-thread race: steer thread collides with turn settlement.
        monkeypatch.setattr(server, "_emit", orig_emit)
        for i in range(25):
            emitted.clear()
            ticket = f"t-race-{i}"
            steer_text = f"RACE-TEXT-{i}"
            barrier = threading.Barrier(2)
            steer_out: list[dict] = []

            def run_once(_msg, **_kw):
                barrier.wait(timeout=5.0)
                return {"final_response": f"reply {i}", "messages": []}

            def send_steer():
                barrier.wait(timeout=5.0)
                steer_out.append(_steer_rpc("sid-race", steer_text, ticket=ticket, rid=f"r-{i}"))

            monkeypatch.setattr(agent, "run_conversation", run_once)
            racer = threading.Thread(target=send_steer, name=f"steer-racer-{i}", daemon=True)
            racer.start()
            _start_turn("sid-race", session, f"prompt {i}")
            racer.join(timeout=5.0)
            _join_all_threads(session)

            assert not racer.is_alive()
            status = steer_out[0]["result"]["status"]
            completes = _completes(emitted)
            assert len(completes) == 1
            steers = completes[0].get("steers") or {}
            if status == "queued":
                assert steers == {ticket: "unread"}, f"iteration {i}: accepted steer missing from message.complete"
            else:
                assert status == "rejected", f"iteration {i}: unexpected status {status!r}"
                assert ticket not in steers
            assert agent._pending_steer is None, f"iteration {i}: steer leaked into agent buffer"
            assert turn_liveness.reconcile_steer_tickets(agent) == {}
    finally:
        db.close()


# ── Manual compression & compute-host mode never report unread wrongly ──


def test_manual_compression_queue_correction_never_reports_unread(monkeypatch, tmp_path):
    """During manual ``session.compress`` (``_manual_compress_turn``), a ticketed steer is queued
    by ``_queue_correction``, runs as the follow-up turn once compression finishes, and never
    emits a false ``unread``."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    monkeypatch.setattr(server, "_require_transcript_owner", lambda _s: None)
    monkeypatch.setattr(server, "_emit_session_info_for_session", lambda _sid, _s: None)
    # Restore real compression-in-flight check so _manual_compress_active triggers _queue_correction.
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda s: bool(s.get("_manual_compress_active")))

    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-mancomp")
    session = _make_session(agent, session_key="sess-mancomp")
    monkeypatch.setitem(server._sessions, "sid-mancomp", session)

    prompts_seen: list[str] = []

    def fake_run(msg, **_kw):
        prompts_seen.append(str(msg))
        return {
            "final_response": "ran after manual compress",
            "messages": [{"role": "user", "content": str(msg)}, {"role": "assistant", "content": "ran after manual compress"}],
        }

    monkeypatch.setattr(agent, "run_conversation", fake_run)
    try:
        with server._manual_compress_turn("sid-mancomp", session):
            resp = _steer_rpc("sid-mancomp", "QUEUED-DURING-MANUAL-COMPRESS", ticket="t-mancomp", rid="r-mc")
            assert resp["result"]["status"] == "queued"
            assert "_turn_steer_gate" not in session
        _join_all_threads(session)

        assert prompts_seen == ["QUEUED-DURING-MANUAL-COMPRESS"]
        completes = _completes(emitted)
        assert len(completes) == 1
        assert "steers" not in completes[0]
        assert agent._pending_steer is None
    finally:
        db.close()


def test_compute_host_compression_queue_never_reports_unread(monkeypatch):
    """Compute-host mode keeps its existing behaviour and never emits a false ``unread``."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    monkeypatch.setattr(server, "_session_uses_compute_host", lambda _s: True)
    monkeypatch.setattr(server, "_session_compression_in_flight", lambda _s: True)
    drained: list[str] = []
    monkeypatch.setattr(server, "_drain_queued_prompt", lambda _rid, sid, s: drained.append(s["queued_prompt"]["text"]) or True)
    monkeypatch.setattr(server, "_release_deferred_active_session_lease", lambda _s: None)
    monkeypatch.setattr(server, "_compute_host_session_info", lambda _s: {})

    session = _make_session(None, running=True, _compute_host_active=True)
    monkeypatch.setitem(server._sessions, "sid-ch", session)

    resp = _steer_rpc("sid-ch", "queued for compute host", ticket="t-ch", rid="r-ch")
    assert resp["result"]["status"] == "queued"
    assert session["queued_prompt"]["text"] == "queued for compute host"
    assert "_turn_steer_gate" not in session

    # Normal compute-host turn.end drains the queued prompt and never emits unread.
    server._on_compute_host_turn_done("r1", "sid-ch", session, {"type": "turn.end"})
    assert drained == ["queued for compute host"]
    assert not any((p.get("steers") or {}).get("t-ch") == "unread" for p in _completes(emitted))

    # Error compute-host turn.error emits message.complete without steers (never false unread).
    session["running"] = True
    session["queued_prompt"] = None
    resp2 = _steer_rpc("sid-ch", "queued before error", ticket="t-ch-err", rid="r-ch2")
    assert resp2["result"]["status"] == "queued"
    server._on_compute_host_turn_done("r2", "sid-ch", session, {"type": "turn.error", "message": "boom"})
    completes = _completes(emitted)
    assert len(completes) == 1
    assert "steers" not in completes[0]
    assert "_turn_steer_gate" not in session


# ── Review regression tests (HIGH 1-3, MEDIUM, LOW a-c, withdraw failure) ──


@pytest.mark.parametrize("compression_active", [False, True])
def test_high1_steer_paused_in_compression_check_cannot_join_turn_b(monkeypatch, tmp_path, compression_active):
    """HIGH 1: a ticketed steer that arrives during turn A and pauses in
    ``_session_compression_in_flight`` must be rejected once turn A ends and turn B starts —
    never accepted into turn B (for both live steer and ``_queue_correction`` paths)."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    _patch_real_submit_rpc(monkeypatch)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-h1")
    session = _make_session(agent, session_key="sess-h1")
    monkeypatch.setitem(server._sessions, "sid-h1", session)

    in_check = threading.Event()
    release_check = threading.Event()
    steer_replies: list[dict] = []

    def slow_compression_check(_sess):
        in_check.set()
        assert release_check.wait(timeout=5.0)
        return compression_active

    monkeypatch.setattr(server, "_session_compression_in_flight", slow_compression_check)
    steer_thread = threading.Thread(
        target=lambda: steer_replies.append(_steer_rpc("sid-h1", "A-ONLY-STEER", ticket="t-a", rid="r-a")),
        daemon=True,
    )

    calls: list[list[str]] = []

    def model_call(api_kwargs):
        calls.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            # Turn A is running: launch A's steer and wait until it pauses in compression check,
            # then queue Turn B through real prompt.submit so Turn B starts as soon as Turn A ends.
            steer_thread.start()
            assert in_check.wait(timeout=5.0)
            busy_resp = _submit_rpc("sid-h1", "turn B", rid="r-sub-b", queued=True)
            assert busy_resp.get("result", {}).get("status") == "queued", busy_resp
            return _mock_response(content="done A", finish_reason="stop")
        if len(calls) == 2:
            # Turn B is now running: release Turn A's paused steer and run a tool so any leaked
            # steer buffered on the agent would be drained into Turn B's next request.
            release_check.set()
            steer_thread.join(timeout=5.0)
            assert not steer_thread.is_alive()
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE_TOOL, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        return _mock_response(content="done B", finish_reason="stop")

    agent._interruptible_api_call = model_call
    try:
        sub_a = _submit_rpc("sid-h1", "turn A", rid="r-sub-a")
        assert sub_a.get("result", {}).get("status") == "streaming", sub_a
        _join_all_threads(session)

        assert len(steer_replies) == 1
        assert steer_replies[0]["result"] == {"status": "rejected", "text": "A-ONLY-STEER"}
        assert len(calls) == 3
        assert not any("A-ONLY-STEER" in text for row in calls for text in row)
        assert [p.get("steers") for p in _completes(emitted)] == [None, None]
        assert agent._pending_steer is None
        assert session.get("queued_prompt") is None
    finally:
        db.close()


def test_high2_mixed_ticketless_and_ticketed_steer_during_tool_then_stop_preserves_ticketless(monkeypatch, tmp_path):
    """HIGH 2: when ticketless and ticketed steers drain together during a tool call and the user
    presses Stop before the next model request, removing the ticketed part must leave the
    ticketless part(s) byte-identical to a ticketless-only run in memory and in SQLite."""

    def _run_tool_stop_case(name: str, steer_specs: list[tuple[str, str | None]]):
        emitted: list[tuple[str, str, dict | None]] = []
        _patch_lightweight_gateway(monkeypatch, emitted)
        _patch_real_submit_rpc(monkeypatch)
        db = _open_store(tmp_path / name)
        sid = f"sid-{name}"
        sess_key = f"sess-{name}"
        agent = _real_agent(db, session_id=sess_key)
        session = _make_session(agent, session_key=sess_key)
        monkeypatch.setitem(server._sessions, sid, session)

        def model_call(_api_kwargs):
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE_TOOL, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])

        _TOOL_HOOKS.clear()
        for idx, (text, ticket) in enumerate(steer_specs):
            _TOOL_HOOKS.append(
                lambda _t=text, _tk=ticket, _i=idx: assert_queued(_steer_rpc(sid, _t, ticket=_tk, rid=f"r-{_i}"))
            )
        _TOOL_HOOKS.append(lambda: assert_interrupted(_interrupt_rpc(sid, rid="r-stop")))
        agent._interruptible_api_call = model_call
        try:
            sub = _submit_rpc(sid, "turn A", rid="r-sub")
            assert sub.get("result", {}).get("status") == "streaming", sub
            _join_all_threads(session)
            transcript = _transcript_texts(db, sess_key)
            history_texts = [str(m.get("content") or "") for m in session["history"]]
            completes = _completes(emitted)
            return transcript, history_texts, completes, agent._pending_steer, turn_liveness.reconcile_steer_tickets(agent)
        finally:
            _TOOL_HOOKS.clear()
            db.close()

    def assert_interrupted(resp: dict) -> None:
        assert resp.get("result", {}).get("status") == "interrupted", resp

    # Baseline 1: two ticketless steers only.
    base_two_db, base_two_mem, base_two_comp, base_two_buf, _ = _run_tool_stop_case(
        "base-two", [("legacy-first", None), ("legacy-second", None)],
    )
    # Mixed 1: ticketed steer sandwiched between two ticketless steers (checks order + no drop/dup).
    mix_mid_db, mix_mid_mem, mix_mid_comp, mix_mid_buf, mix_mid_rec = _run_tool_stop_case(
        "mix-mid", [("legacy-first", None), ("tracked-mid", "t-mid"), ("legacy-second", None)],
    )
    assert mix_mid_db == base_two_db
    assert mix_mid_mem == base_two_mem
    assert not any("tracked-mid" in text for text in mix_mid_db)
    assert not any("tracked-mid" in text for text in mix_mid_mem)
    assert base_two_comp[0].get("steers") is None
    assert mix_mid_comp[0]["status"] == "interrupted"
    assert mix_mid_comp[0]["steers"] == {"t-mid": "unread"}
    assert base_two_buf is None and mix_mid_buf is None and mix_mid_rec == {}

    # Baseline 2: one ticketless steer only.
    base_one_db, base_one_mem, _, _, _ = _run_tool_stop_case("base-one", [("legacy-after", None)])
    # Mixed 2: ticketed steer BEFORE ticketless steer.
    mix_first_db, mix_first_mem, mix_first_comp, mix_first_buf, mix_first_rec = _run_tool_stop_case(
        "mix-first", [("tracked-before", "t-before"), ("legacy-after", None)],
    )
    assert mix_first_db == base_one_db
    assert mix_first_mem == base_one_mem
    assert not any("tracked-before" in text for text in mix_first_db)
    assert mix_first_comp[0]["status"] == "interrupted"
    assert mix_first_comp[0]["steers"] == {"t-before": "unread"}
    assert mix_first_buf is None and mix_first_rec == {}


def test_high3a_stop_before_worker_ready_never_accepts_then_drops_ticket(monkeypatch, tmp_path):
    """HIGH 3a: a Stop landing after ``prompt.submit`` claimed the turn but before the worker
    passes ``_wait_agent_for_prompt`` emits only ``error`` (no ``message.complete``). A ticketed
    steer in that pre-ready window must be refused (``rejected``) rather than accepted and
    silently discarded."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    _patch_real_submit_rpc(monkeypatch)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-h3a")
    session = _make_session(agent, session_key="sess-h3a")
    monkeypatch.setitem(server._sessions, "sid-h3a", session)

    in_wait = threading.Event()
    release_wait = threading.Event()

    def paused_wait(_sess, _rid, _sid):
        in_wait.set()
        assert release_wait.wait(timeout=5.0)

    monkeypatch.setattr(server, "_wait_agent_for_prompt", paused_wait)
    try:
        sub = _submit_rpc("sid-h3a", "turn A", rid="r-sub")
        assert sub.get("result", {}).get("status") == "streaming", sub
        assert in_wait.wait(timeout=5.0)

        steer_resp = _steer_rpc("sid-h3a", "cancel before launch", ticket="t-early", rid="r-early")
        stop_resp = _interrupt_rpc("sid-h3a", rid="r-stop")
        release_wait.set()
        _join_all_threads(session)

        assert steer_resp["result"] == {"status": "rejected", "text": "cancel before launch"}
        assert stop_resp["result"]["status"] == "interrupted"
        assert _completes(emitted) == []
        assert any(kind == "error" for kind, _, _ in emitted)
        assert agent._pending_steer is None
        assert turn_liveness.reconcile_steer_tickets(agent) == {}
    finally:
        db.close()


def test_high3b_exception_after_settle_preserves_steers_on_recovery_complete_and_reports_once(monkeypatch, tmp_path):
    """HIGH 3b: (a) an exception after ``_complete_turn_payload`` settled tickets but before
    ``message.complete`` is emitted still carries ``steers`` on the recovery ``message.complete``;
    (b) an exception after ``message.complete`` was already emitted does not report them twice."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    _patch_real_submit_rpc(monkeypatch)
    monkeypatch.setattr(server, "_CRASH_LOG", str(tmp_path / "crash.log"))
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-h3b")
    session = _make_session(agent, session_key="sess-h3b")
    monkeypatch.setitem(server._sessions, "sid-h3b", session)

    real_render = server.render_message
    try:
        # (a) Exception inside render_message (after settlement, before message.complete emit).
        def fail_render(raw, cols):
            if raw == "ok-render-fault":
                raise ValueError("render fault")
            return real_render(raw, cols)

        monkeypatch.setattr(server, "render_message", fail_render)

        def api_a(_kw):
            assert_queued(_steer_rpc("sid-h3b", "LATE-RENDER-FAULT", ticket="t-render", rid="r-rf"))
            return _mock_response(content="ok-render-fault", finish_reason="stop")

        agent._interruptible_api_call = api_a
        assert _submit_rpc("sid-h3b", "turn A", rid="r-sub-a")["result"]["status"] == "streaming"
        _join_all_threads(session)

        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["status"] == "error"
        assert completes[0]["steers"] == {"t-render": "unread"}
        assert agent._pending_steer is None

        # (b) Exception AFTER message.complete succeeded: tickets are reported once only.
        monkeypatch.setattr(server, "render_message", real_render)
        emitted.clear()
        monkeypatch.setattr(
            server, "_after_complete_turn", lambda *_a, **_k: (_ for _ in ()).throw(RuntimeError("post-emit boom")),
        )

        def api_b(_kw):
            assert_queued(_steer_rpc("sid-h3b", "LATE-POST-EMIT", ticket="t-once", rid="r-once"))
            return _mock_response(content="ok-post-emit", finish_reason="stop")

        agent._interruptible_api_call = api_b
        assert _submit_rpc("sid-h3b", "turn B", rid="r-sub-b")["result"]["status"] == "streaming"
        _join_all_threads(session)

        completes = _completes(emitted)
        assert len(completes) == 2
        assert completes[0]["status"] == "complete"
        assert completes[0]["steers"] == {"t-once": "unread"}
        assert completes[1]["status"] == "error"
        assert "steers" not in completes[1]
        assert agent._pending_steer is None
    finally:
        db.close()


def test_medium_stop_during_admit_cannot_be_erased_by_clear_interrupt(monkeypatch, tmp_path):
    """MEDIUM: ``_admit_prompt_turn`` keeps the generation check and ``clear_interrupt()`` in one
    atomic ``history_lock`` block so a Stop cannot land between them and be erased."""
    import sys

    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    _patch_real_submit_rpc(monkeypatch)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-med")
    session = _make_session(agent, session_key="sess-med")
    monkeypatch.setitem(server._sessions, "sid-med", session)

    stop_done = threading.Event()

    class _AfterAdmitLock:
        def __init__(self):
            self._lock = threading.Lock()
            self._fired = False

        def acquire(self, *a, **k):
            return self._lock.acquire(*a, **k)

        def release(self):
            self._lock.release()

        def locked(self):
            return self._lock.locked()

        def __enter__(self):
            self._lock.acquire()
            return self

        def __exit__(self, *a):
            self._lock.release()
            if not self._fired and sys._getframe(1).f_code.co_name == "_admit_prompt_turn":
                self._fired = True

                def _fire_stop():
                    try:
                        _interrupt_rpc("sid-med", rid="r-stop")
                    finally:
                        stop_done.set()

                stop_thread = threading.Thread(target=_fire_stop, daemon=True)
                stop_thread.start()
                assert stop_done.wait(timeout=5.0)
                stop_thread.join(timeout=5.0)

    session["history_lock"] = _AfterAdmitLock()
    session["_run_thread"] = threading.current_thread()
    session["running"] = True

    model_calls: list[int] = []

    def model_call(_kw):
        model_calls.append(1)
        if agent._interrupt_requested:
            raise InterruptedError("stopped")
        return _mock_response(content="should not run", finish_reason="stop")

    agent._interruptible_api_call = model_call
    try:
        server._run_prompt_submit(
            "r-q", "sid-med", session, "queued prompt",
            queued_prompt_generation=int(session.get("_queued_prompt_generation", 0)),
        )
        _join_all_threads(session)

        assert stop_done.is_set()
        assert model_calls == []
        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["status"] == "interrupted"
    finally:
        db.close()


def test_low_a_early_cancel_atomic_lock_cannot_release_turn_b_slot(monkeypatch, tmp_path):
    """LOW a: ``_run_after_agent_ready``'s early-cancel path checks cancellation and releases
    ``running`` / ``inflight_turn`` in one atomic ``history_lock`` block so turn A cannot release
    a newly admitted turn B's slot."""
    import sys

    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    _patch_real_submit_rpc(monkeypatch)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-lowa")
    session = _make_session(agent, session_key="sess-lowa")
    monkeypatch.setitem(server._sessions, "sid-lowa", session)

    in_wait = threading.Event()
    release_wait = threading.Event()
    turn_b_result: list[dict] = []
    turn_b_started = threading.Event()
    turn_b_done = threading.Event()

    def paused_wait(_sess, _rid, _sid):
        in_wait.set()
        assert release_wait.wait(timeout=5.0)

    monkeypatch.setattr(server, "_wait_agent_for_prompt", paused_wait)

    class _AfterReadyLock:
        def __init__(self):
            self._lock = threading.Lock()
            self._fired = False

        def acquire(self, *a, **k):
            return self._lock.acquire(*a, **k)

        def release(self):
            self._lock.release()

        def locked(self):
            return self._lock.locked()

        def __enter__(self):
            self._lock.acquire()
            return self

        def __exit__(self, *a):
            self._lock.release()
            if not self._fired and sys._getframe(1).f_code.co_name == "_run_after_agent_ready":
                self._fired = True

                def _claim_turn_b():
                    try:
                        turn_b_started.set()
                        err, _ = server._lock_in_submit_turn("r-b", "sid-lowa", session, "turn B", {}, False, None, None, None)
                        turn_b_result.append({"err": err, "running": session["running"], "inflight": session.get("inflight_turn")})
                    finally:
                        turn_b_done.set()

                th_b = threading.Thread(target=_claim_turn_b, daemon=True)
                th_b.start()
                assert turn_b_done.wait(timeout=5.0)
                th_b.join(timeout=5.0)

    session["history_lock"] = _AfterReadyLock()
    try:
        assert _submit_rpc("sid-lowa", "turn A", rid="r-sub-a")["result"]["status"] == "streaming"
        assert in_wait.wait(timeout=5.0)
        assert _interrupt_rpc("sid-lowa", rid="r-stop")["result"]["status"] == "interrupted"
        release_wait.set()
        _join_all_threads(session)

        assert turn_b_started.is_set() and len(turn_b_result) == 1
        assert turn_b_result[0]["err"] is None
        # Turn A's early-cancel returned WITHOUT clobbering Turn B's claimed running/inflight slot.
        assert session["running"] is True
        assert isinstance(session.get("inflight_turn"), dict)
        assert session["inflight_turn"].get("user") == "turn B"
    finally:
        db.close()


def test_low_b_steer_before_run_thread_exists_cannot_enter_next_turn(monkeypatch, tmp_path):
    """LOW b: a ticketed steer arriving after ``prompt.submit`` claims ``running=True`` but before
    ``_run_thread`` starts (so Stop clears ``running`` immediately) must be rejected and never
    enter the next turn."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    _patch_real_submit_rpc(monkeypatch)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-lowb")
    session = _make_session(agent, session_key="sess-lowb")
    monkeypatch.setitem(server._sessions, "sid-lowb", session)

    before_thread = threading.Event()
    release_submit = threading.Event()
    steer_replies: list[dict] = []
    stop_replies: list[dict] = []

    def pause_before_thread(*_a, **_k):
        before_thread.set()
        assert release_submit.wait(timeout=5.0)

    monkeypatch.setattr(server, "_persist_session_row_for_submit", pause_before_thread)

    calls: list[list[str]] = []

    def model_call(api_kwargs):
        calls.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE_TOOL, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        return _mock_response(content="done B", finish_reason="stop")

    agent._interruptible_api_call = model_call
    try:
        sub_a_holder: list[dict] = []
        sub_a_thread = threading.Thread(
            target=lambda: sub_a_holder.append(_submit_rpc("sid-lowb", "turn A", rid="r-sub-a")),
            daemon=True,
        )
        sub_a_thread.start()
        assert before_thread.wait(timeout=5.0)

        # Turn A claimed running=True, but _run_thread does not exist yet.
        assert session.get("running") is True
        assert session.get("_run_thread") is None
        steer_replies.append(_steer_rpc("sid-lowb", "OLD-TURN-TEXT", ticket="t-prethread", rid="r-pt"))
        stop_replies.append(_interrupt_rpc("sid-lowb", rid="r-stop"))
        release_submit.set()
        sub_a_thread.join(timeout=5.0)
        _join_all_threads(session)

        assert steer_replies[0]["result"] == {"status": "rejected", "text": "OLD-TURN-TEXT"}
        assert stop_replies[0]["result"]["status"] == "interrupted"
        assert agent._pending_steer is None

        # Start Turn B normally (restore fast _persist_session_row_for_submit).
        monkeypatch.setattr(server, "_persist_session_row_for_submit", lambda *_a, **_k: None)
        emitted.clear()
        assert _submit_rpc("sid-lowb", "turn B", rid="r-sub-b")["result"]["status"] == "streaming"
        _join_all_threads(session)

        assert len(calls) == 2
        assert not any("OLD-TURN-TEXT" in text for row in calls for text in row)
        assert [p.get("steers") for p in _completes(emitted)] == [None]
    finally:
        db.close()


def test_low_c_blocked_at_expansion_never_accepts_ticketed_steer(monkeypatch, tmp_path):
    """LOW c: a blocked ``@``-expansion exits ``run_body`` with only an ``error`` event and no
    ``message.complete``. A ticketed steer arriving during ``@``-expansion must be rejected
    rather than accepted and silently settled without a ``message.complete``."""
    import agent.context_references as cr

    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    _patch_real_submit_rpc(monkeypatch)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-lowc")
    session = _make_session(agent, session_key="sess-lowc")
    monkeypatch.setitem(server._sessions, "sid-lowc", session)

    steer_replies: list[dict] = []

    def blocked_expand(*_a, **_k):
        steer_replies.append(_steer_rpc("sid-lowc", "DURING-EXPANSION", ticket="t-at", rid="r-at"))
        return SimpleNamespace(blocked=True, warnings=["Context injection refused."], message="")

    monkeypatch.setattr(cr, "preprocess_context_references", blocked_expand)
    try:
        sub = _submit_rpc("sid-lowc", "look @file:x", rid="r-sub")
        assert sub.get("result", {}).get("status") == "streaming", sub
        _join_all_threads(session)

        assert len(steer_replies) == 1
        assert steer_replies[0]["result"] == {"status": "rejected", "text": "DURING-EXPANSION"}
        assert _completes(emitted) == []
        assert any(kind == "error" for kind, _, _ in emitted)
        assert agent._pending_steer is None
        assert turn_liveness.reconcile_steer_tickets(agent) == {}
    finally:
        db.close()


def test_withdraw_steer_exception_reports_unconfirmed_and_does_not_leak_to_next_turn(monkeypatch, tmp_path):
    """If ``agent.withdraw_steer`` raises during settlement, the ticket stays ``unconfirmed`` and
    best-effort cleanup removes the ticketed text so it cannot leak into a later turn."""
    emitted: list[tuple[str, str, dict | None]] = []
    _patch_lightweight_gateway(monkeypatch, emitted)
    _patch_real_submit_rpc(monkeypatch)
    db = _open_store(tmp_path)
    agent = _real_agent(db, session_id="sess-wd")
    session = _make_session(agent, session_key="sess-wd")
    monkeypatch.setitem(server._sessions, "sid-wd", session)

    calls: list[list[str]] = []

    def model_call(api_kwargs):
        calls.append([str(m.get("content") or "") for m in api_kwargs.get("messages", [])])
        if len(calls) == 1:
            assert_queued(_steer_rpc("sid-wd", "A-ONLY-FAIL-WD", ticket="t-wd", rid="r-wd"))
            return _mock_response(content="done A", finish_reason="stop")
        if len(calls) == 2:
            call = SimpleNamespace(id="c1", type="function", function=SimpleNamespace(name=_PROBE_TOOL, arguments="{}"))
            return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])
        return _mock_response(content="done B", finish_reason="stop")

    agent._interruptible_api_call = model_call
    try:
        with monkeypatch.context() as m:
            m.setattr(agent, "withdraw_steer", lambda _ticket: (_ for _ in ()).throw(RuntimeError("unavailable")))
            assert _submit_rpc("sid-wd", "turn A", rid="r-sub-a")["result"]["status"] == "streaming"
            _join_all_threads(session)

        completes = _completes(emitted)
        assert len(completes) == 1
        assert completes[0]["steers"] == {"t-wd": "unconfirmed"}
        assert agent._pending_steer is None

        emitted.clear()
        assert _submit_rpc("sid-wd", "turn B", rid="r-sub-b")["result"]["status"] == "streaming"
        _join_all_threads(session)

        assert len(calls) == 3
        assert not any("A-ONLY-FAIL-WD" in text for row in calls for text in row)
        assert _completes(emitted)[0].get("steers") is None
    finally:
        db.close()
