"""One send per confirmed owner; native fence refusals are terminal."""

import contextvars
import json
import os
import queue
import threading
import time
from types import SimpleNamespace

import pytest

import agent.managed_worker as worker_module
import agent.runtime_session_store as store_module
from agent.managed_worker import _adopt_worker
from agent.managed_worker_detach.channel import DetachableChannel, DetachedRPC
from agent.runtime_session_store import (
    WorkerCallDeadline,
    WorkerOwnerStarting,
    WorkerOwnerUnavailable,
    WorkerPersistenceError,
    WorkerReceiptTimeout,
    WorkerRPC,
    _OwnerLink,
)


@pytest.mark.parametrize('mode,operation,expected_epochs', [
    ('attached', 'transcript.append', [8]),
    ('ambiguous', 'transcript.append', [8]),
    ('stale_epoch', 'transcript.append', [8, 9]),
    ('no_handoff', 'transcript.append', [8]),
    ('same_epoch', 'transcript.append', [8]),
    ('repeated_stale', 'transcript.append', [8, 9]),
    ('permission_denied', 'transcript.append', [8]),
    ('stale_generation', 'transcript.append', [8]),
    ('admission_conflict', 'transcript.append', [8]),
    ('reattached', 'transcript.append', [8, 9]),
    ('stale_epoch', 'execution.finish', [8, 9]),
    ('no_handoff', 'execution.finish', [8]),
    ('same_epoch', 'execution.finish', [8]),
    ('repeated_stale', 'execution.finish', [8, 9]),
    ('ambiguous', 'execution.finish', [8]),
    ('permission_denied', 'execution.finish', [8]),
    ('stale_generation', 'execution.finish', [8]),
    ('admission_conflict', 'execution.finish', [8]),
])
def test_detached_rpc_send_epochs(mode, operation, expected_epochs):
    sent = []
    channel = SimpleNamespace(lock=threading.RLock(), epoch=8, attachments=1, orphaned=False, reattached_at=0)
    rpc = WorkerRPC.__new__(WorkerRPC)
    rpc.lock, rpc.request_id, rpc.link = threading.Lock(), 0, None

    def advance():
        channel.attachments, channel.epoch = 2, 9

    def wait_for_attachment(seen):
        if channel.attachments != seen:
            return True
        if mode == 'reattached' and seen == 1:
            advance()
            return True
        return False

    class Replies:
        def get(self, *, timeout):
            if mode == 'repeated_stale':
                channel.attachments += 1
                channel.epoch += 1
                return {'error': {'message': 'stale_epoch'}}
            if len(sent) == 1:
                if mode in ('ambiguous', 'reattached'):
                    raise queue.Empty
                if mode in ('stale_epoch', 'permission_denied', 'stale_generation', 'admission_conflict'):
                    advance()  # Only stale_epoch after verified newer-epoch handoff may retry once.
                    return {'error': {'message': mode}}
                if mode == 'no_handoff':
                    return {'error': {'message': 'stale_epoch'}}
                if mode == 'same_epoch':
                    channel.attachments += 1
                    return {'error': {'message': 'stale_epoch'}}
            return {'result': {'count': 1}}

    def connect():
        link = _OwnerLink.__new__(_OwnerLink)
        link.ws = SimpleNamespace(send=lambda raw: sent.append(json.loads(raw)), close=lambda: None)
        link.attachment, link.awaiting, link.replies = channel.attachments, None, Replies()
        rpc.link = link
        return link

    channel.await_reattach, rpc._connection = wait_for_attachment, connect
    detached = DetachedRPC(rpc, channel)
    params = dict(execution_id='fixture', epoch=7, generation=3, sequence=4,
                  operation=operation, payload={} if operation == 'execution.finish' else {
                      'messages': [{'role': 'assistant', 'content': 'fixture'}]})
    if mode not in ('attached', 'reattached', 'stale_epoch'):
        error = 'worker_receipt_timeout' if mode == 'ambiguous' else mode
        if mode in ('no_handoff', 'same_epoch', 'repeated_stale'):
            error = 'stale_epoch'
        with pytest.raises((WorkerPersistenceError, TimeoutError), match=error):
            detached('worker.persist', **params)
    else:
        assert detached('worker.persist', **params) == {'count': 1}
    assert [frame['params'] for frame in sent] == [params | {'epoch': epoch} for epoch in expected_epochs]


class _AdoptChannel:
    """The DetachableChannel surface ``_adopt_worker`` reads: the attachment a successor confirmed."""

    def __init__(self, *, epoch, attachments):
        self.lock, self.orphaned, self.epoch, self.attachments = threading.RLock(), False, epoch, attachments

    def await_reattach(self, seen):
        return self.attachments > seen


@pytest.mark.parametrize('case,channel,replies,result', [
    # The owner stopped mid-adoption and its successor reattached at epoch 2: the turn follows it.
    ('successor_confirmed', dict(epoch=2, attachments=1), [2], ('adopted', 2, 1)),
    # Discovery failed before sending (no owner between gateways): one retry, once a successor confirmed.
    ('pre_send_failure', dict(epoch=2, attachments=1), ['unavailable', 2], ('adopted', 2, 2)),
    ('pre_send_no_successor', dict(epoch=None, attachments=0), ['unavailable', 2], ('unavailable', 1, 1)),
    # A newer epoch nobody confirmed on the control channel is not this worker's owner.
    ('unconfirmed_epoch', dict(epoch=None, attachments=0), [2], ('stale_epoch', 1, 1)),
    ('other_epoch', dict(epoch=3, attachments=1), [2], ('stale_epoch', 1, 1)),
    # A lost acknowledgement is ambiguous: never resent.
    ('ambiguous', dict(epoch=2, attachments=1), ['timeout', 2], ('timeout', 1, 1)),
    ('same_owner', dict(epoch=None, attachments=0), [1], ('adopted', 1, 1)),
])
def test_adoption_follows_only_a_confirmed_successor(case, channel, replies, result):
    sent = []
    errors = {'unavailable': WorkerOwnerUnavailable('owner_unavailable'), 'timeout': WorkerReceiptTimeout('lost')}

    def rpc(method, **params):
        sent.append((method, params))
        reply = replies[len(sent) - 1]
        if reply in errors:
            raise errors[reply]
        return {'owner_epoch': reply}

    scope = {'session_id': 's', 'execution_id': 'admission-worker:a', 'generation': 3, 'epoch': 1}
    try:
        _adopt_worker(rpc, scope, _AdoptChannel(**channel))
        verdict = 'adopted'
    except WorkerOwnerUnavailable:
        verdict = 'unavailable'
    except WorkerReceiptTimeout:
        verdict = 'timeout'
    except RuntimeError as exc:
        verdict = str(exc)
    assert (verdict, scope['epoch'], len(sent)) == result
    assert all(method == 'worker.adopt' and 'epoch' not in params for method, params in sent)


class _Adopted(Exception):
    pass


def test_a_detachable_worker_reads_its_controls_while_it_adopts(tmp_path, monkeypatch):
    """An owner that stops while ``worker.adopt`` is in flight is only noticed (and the worker only
    listens for its successor) if the controls reader already runs; the turn then carries the
    successor's confirmed epoch into its store."""
    reading, stores = [], []
    read_end, write_end = os.pipe()

    class RPC:
        def __init__(self, home):
            self.owner_attachment = None

        def __call__(self, method, **params):
            reading.append(any(t.name == 'managed-controls' and t.is_alive() for t in threading.enumerate()))
            return {'owner_epoch': 2}

        def close(self):
            pass

    def store(rpc, scope, outbox, adopted):
        stores.append(scope['epoch'])
        raise _Adopted

    monkeypatch.setattr(worker_module, 'bind_worker_policy', lambda frame: None)
    # The owner EOF this test ends with would otherwise end the test process as it ends a worker.
    monkeypatch.setattr(worker_module, '_die_with_owner', lambda *a, **k: None)
    monkeypatch.setattr(worker_module, '_drain_background_delegations', lambda *a: None)
    monkeypatch.setattr(store_module, 'WorkerRPC', RPC)
    monkeypatch.setattr(store_module, 'RuntimeSessionStore', store)
    channel = _AdoptChannel(epoch=2, attachments=1)
    channel.send = lambda *a, **k: None
    frame = {'home': str(tmp_path), 'route': 'route', 'detach_v1': {'socket': str(tmp_path / 'w.sock')},
             'scope': {'session_id': 's', 'execution_id': 'admission-worker:a', 'generation': 3, 'epoch': 1}}
    try:
        with pytest.raises(_Adopted):
            # A fresh context: the turn's runtime scope binding must not outlive this test.
            contextvars.Context().run(worker_module.execute, frame, channel, controls_in=os.fdopen(read_end, 'rb'))
    finally:
        os.close(write_end)
        for reader in [t for t in threading.enumerate() if t.name == 'managed-controls']:
            reader.join(timeout=10)
    assert reading == [True] and stores == [2]


def _persist_params(epoch=7):
    return dict(
        execution_id='fixture',
        epoch=epoch,
        generation=3,
        sequence=4,
        operation='transcript.append',
        payload={'messages': [{'role': 'assistant', 'content': 'fixture'}]},
    )


def test_detached_call_by_remembers_lost_receipt_when_deadline_expires_after_reattach():
    """3a: a lost receipt followed by successor reattach and deadline expiry before resend must
    still raise the lost-outcome exception, never downgrade it to retryable WorkerCallDeadline."""
    calls = []
    channel = SimpleNamespace(lock=threading.RLock(), epoch=8, attachments=1, orphaned=False, reattached_at=None)
    deadline_box = []

    def await_reattach(seen, *, deadline=None):
        channel.attachments, channel.epoch = 2, 9
        channel.reattached_at = time.monotonic()
        # Simulate the successor attaching right as the caller's deadline passes.
        wait = (deadline_box[0] - time.monotonic()) + 0.01
        if wait > 0:
            time.sleep(wait)  # health: allow HX013 -- advance real clock past deadline
        return True

    channel.await_reattach = await_reattach

    class StubRPC:
        owner_attachment = None

        def call_by(self, deadline, method, /, **params):
            calls.append(params['epoch'])
            raise WorkerReceiptTimeout('worker_receipt_timeout')

    detached = DetachedRPC(StubRPC(), channel)
    deadline_box.append(time.monotonic() + 0.05)
    with pytest.raises(WorkerReceiptTimeout, match='worker_receipt_timeout'):
        detached.call_by(deadline_box[0], 'worker.persist', **_persist_params())
    assert calls == [8]


@pytest.mark.parametrize('prior_loss', [False, True])
def test_detached_call_by_starting_owner_at_deadline_respects_prior_send(prior_loss):
    """3b: a reattached owner still starting at the deadline raises retryable WorkerCallDeadline
    when nothing was ever sent, but keeps the earlier lost receipt when something may have been."""
    now = time.monotonic()
    channel = SimpleNamespace(
        lock=threading.RLock(),
        epoch=8,
        attachments=1,
        orphaned=False,
        reattached_at=None if prior_loss else now,
    )
    attempts = []

    def await_reattach(seen, *, deadline=None):
        if prior_loss and seen == 1:
            channel.attachments, channel.epoch = 2, 9
            channel.reattached_at = time.monotonic()
            return True
        if deadline is not None:
            left = deadline - time.monotonic()
            if left > 0:
                time.sleep(left)  # health: allow HX013 -- wait to caller deadline
        return False

    channel.await_reattach = await_reattach

    class StubRPC:
        owner_attachment = None

        def call_by(self, deadline, method, /, **params):
            attempts.append(params['epoch'])
            if prior_loss and len(attempts) == 1:
                raise WorkerReceiptTimeout('worker_receipt_timeout')
            raise WorkerOwnerStarting('owner_unavailable')

    detached = DetachedRPC(StubRPC(), channel)
    deadline = time.monotonic() + 0.08
    expected = WorkerReceiptTimeout if prior_loss else WorkerCallDeadline
    with pytest.raises(expected):
        detached.call_by(deadline, 'worker.persist', **_persist_params())
    assert attempts[0] == 8
    if prior_loss:
        assert 9 in attempts


def test_detached_call_by_respects_deadline_waiting_for_attachment_lock(tmp_path):
    """3c: waiting on channel.lock (in call_by or owner_attachment) must stop at the deadline."""
    channel = DetachableChannel(open(os.devnull, 'wb'), str(tmp_path / 'w.sock'), {})
    try:
        # Case 1: channel.lock held when DetachedRPC.call_by starts.
        sent = []

        class StubRPC:
            owner_attachment = None

            def call_by(self, deadline, method, /, **params):
                sent.append(params)
                return {'ok': True}

        detached = DetachedRPC(StubRPC(), channel)
        held, release = threading.Event(), threading.Event()

        def hold_lock():
            with channel.lock:
                held.set()
                release.wait(0.6)

        holder = threading.Thread(target=hold_lock)
        holder.start()
        assert held.wait(5)
        try:
            started = time.monotonic()
            with pytest.raises(WorkerCallDeadline, match='worker_call_deadline'):
                detached.call_by(started + 0.1, 'worker.persist', **_persist_params())
            elapsed = time.monotonic() - started
        finally:
            release.set()
            holder.join(5)
        assert elapsed < 0.35, f'call_by blocked on attachment lock for {elapsed:.3f}s'
        assert sent == []

        # Case 2: channel.lock acquired after call_by's snapshot, before WorkerRPC reads owner_attachment.
        rpc = WorkerRPC(tmp_path)
        detached_rpc = DetachedRPC(rpc, channel)
        held2, release2 = threading.Event(), threading.Event()

        def hold_lock_for_attachment():
            with channel.lock:
                held2.set()
                release2.wait(0.6)

        orig_connect_by = rpc._connect_by

        def lock_then_connect(deadline):
            t = threading.Thread(target=hold_lock_for_attachment)
            t.start()
            assert held2.wait(5)
            try:
                return orig_connect_by(deadline)
            finally:
                release2.set()
                t.join(5)

        rpc._connect_by = lock_then_connect
        started2 = time.monotonic()
        with pytest.raises(WorkerCallDeadline, match='worker_call_deadline'):
            detached_rpc.call_by(started2 + 0.1, 'worker.persist', **_persist_params())
        elapsed2 = time.monotonic() - started2
        assert elapsed2 < 0.35, f'owner_attachment blocked on attachment lock for {elapsed2:.3f}s'
    finally:
        channel.stream.close()
