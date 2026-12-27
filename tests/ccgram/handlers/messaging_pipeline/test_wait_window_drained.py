"""Window-scoped interactive wait (issue #432).

The question keyboard must render after its own window's queued messages,
without waiting for the user's other topics: the per-window ledger mirrors
the queue's puts and settles, and the interactive path waits on it instead
of the whole-user queue.join().
"""

import asyncio

from ccgram.handlers.messaging_pipeline import message_queue as mq


class TestWaitWindowDrained:
    def setup_method(self) -> None:
        mq._window_unfinished.clear()
        mq._window_drained_events.clear()
        mq._window_underflow_log_last_at.clear()

    def teardown_method(self) -> None:
        # Pure-ledger tests spawn no worker, so the autouse shutdown
        # fixture does not fire: reset all three dicts unconditionally.
        mq._window_unfinished.clear()
        mq._window_drained_events.clear()
        mq._window_underflow_log_last_at.clear()

    async def test_foreign_window_backlog_does_not_block(self) -> None:
        mq._track_window_put(100, "@foreign")

        await asyncio.wait_for(mq.wait_window_drained(100, "@mine"), timeout=0.5)

    async def test_same_window_work_delays_until_settled(self) -> None:
        mq._track_window_put(100, "@mine")
        waiter = asyncio.create_task(mq.wait_window_drained(100, "@mine"))
        await asyncio.sleep(0.1)
        assert not waiter.done(), "same-window work must delay the wait"

        mq._track_window_done(100, "@mine")
        await asyncio.wait_for(waiter, timeout=0.5)

    async def test_never_seen_window_returns_immediately(self) -> None:
        await asyncio.wait_for(mq.wait_window_drained(100, "@never"), timeout=0.5)

    async def test_multiple_puts_need_matching_settles(self) -> None:
        for _ in range(3):
            mq._track_window_put(100, "@mine")
        mq._track_window_done(100, "@mine")
        mq._track_window_done(100, "@mine")

        waiter = asyncio.create_task(mq.wait_window_drained(100, "@mine"))
        await asyncio.sleep(0.1)
        assert not waiter.done()

        mq._track_window_done(100, "@mine")
        await asyncio.wait_for(waiter, timeout=0.5)


async def test_enqueue_to_settle_round_trip_drains_the_window(
    monkeypatch,
) -> None:
    """Wired-path proof: real enqueue, worker settle, merge included.

    A dropped settle in any wired loop would leave the ledger positive and
    only surface as a 90 s interactive wait in production; this catches it
    in the suite.
    """
    from unittest.mock import MagicMock

    mq._window_unfinished.clear()
    mq._window_drained_events.clear()
    mq._message_queues.clear()
    mq._queue_workers.clear()
    mq._queue_locks.clear()
    mq._message_queues[100] = asyncio.Queue()
    mq._queue_locks[100] = asyncio.Lock()
    # Land the enqueues: without a live window and a router binding the
    # ghost-window gate skips them and the test would pass vacuously.
    monkeypatch.setattr(mq, "_is_ghost_window_task_at_enqueue", lambda _: False)
    monkeypatch.setattr(mq, "is_window_live", lambda _: True)

    client = MagicMock()
    worker = asyncio.create_task(mq._message_queue_worker(client, 100))
    mq._queue_workers[100] = worker  # exactly one worker on this queue
    try:
        # Sends fail against the mock client; the worker settles every
        # task regardless, which is exactly the ledger path under test.
        await mq.enqueue_content_message(
            client,
            100,
            "@mine",
            ["part one"],
            thread_id=42,
            content_type="text",
            chat_id=-100,
        )
        await mq.enqueue_content_message(
            client,
            100,
            "@mine",
            ["part two"],
            thread_id=42,
            content_type="text",
            chat_id=-100,
        )
        await asyncio.wait_for(mq.wait_window_drained(100, "@mine"), timeout=2.0)
        assert mq._window_unfinished.get(100, {}).get("@mine", 0) == 0
    finally:
        worker.cancel()
        import contextlib

        with contextlib.suppress(asyncio.CancelledError):
            await worker
        # The deliberately never-settled foreign task would otherwise
        # stall the shutdown drain for the full 10 s default.
        await mq.shutdown_workers(drain_timeout=0.1)


async def test_put_after_drain_reblocks_until_settled() -> None:
    """A put during or after a wait must re-arm it (issue #432).

    Guards the count re-check in wait_window_drained: a waiter arriving
    after a drain must not return while fresh work is outstanding. (The
    event.clear() in _track_window_put is belt-and-braces: a drain pops
    the event before setting it, so no registered event is ever set when
    a put runs.)
    """
    mq._window_unfinished.clear()
    mq._window_drained_events.clear()
    try:
        mq._track_window_put(100, "@mine")
        mq._track_window_done(100, "@mine")
        await asyncio.wait_for(mq.wait_window_drained(100, "@mine"), timeout=0.5)

        mq._track_window_put(100, "@mine")
        waiter = asyncio.create_task(mq.wait_window_drained(100, "@mine"))
        await asyncio.sleep(0.1)
        assert not waiter.done(), "a new put must re-block the wait"

        mq._track_window_done(100, "@mine")
        await asyncio.wait_for(waiter, timeout=0.5)
    finally:
        mq._window_unfinished.clear()
        mq._window_drained_events.clear()


async def test_real_foreign_enqueue_does_not_delay_the_keyboard(monkeypatch) -> None:
    """Routing-level acceptance (issue #432): the wired path, real enqueue.

    Work enqueued for ANOTHER window through the real enqueue function must
    not delay the interactive branch. A dropped _track_window_put in the
    enqueue path regresses the fix to an instant keyboard while every other
    test stays green, so this drives the full chain.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    from ccgram.handlers.messaging_pipeline import message_routing
    from tests.ccgram.handlers.messaging_pipeline.test_message_routing import _make_msg

    mq._window_unfinished.clear()
    mq._window_drained_events.clear()
    mq._message_queues.clear()
    mq._queue_workers.clear()
    mq._queue_locks.clear()
    mq._message_queues[100] = asyncio.Queue()
    mq._queue_locks[100] = asyncio.Lock()
    monkeypatch.setattr(mq, "_is_ghost_window_task_at_enqueue", lambda _: False)
    monkeypatch.setattr(mq, "is_window_live", lambda _: True)
    # The real enqueue would spawn a worker that drains the foreign task
    # in milliseconds; pin the queue getter so the task stays queued
    # forever, which is exactly the backlog the old queue.join() waited on.
    monkeypatch.setattr(mq, "get_or_create_queue", lambda *_: mq._message_queues[100])

    client = MagicMock()
    landed = await mq.enqueue_content_message(
        client,
        100,
        "@foreign",
        ["queued work"],
        thread_id=7,
        content_type="text",
    )
    assert landed is True
    try:
        with (
            patch.object(
                message_routing, "handle_interactive_ui", new_callable=AsyncMock
            ) as hui,
            patch.object(
                message_routing.session_query,
                "find_users_for_session",
                lambda _sid: [(100, "@5", 42, -100)],
            ),
            patch.object(
                message_routing,
                "_INTERACTIVE_WINDOW_DRAIN_TIMEOUT_S",
                5.0,
            ),
            patch.object(
                message_routing,
                "get_or_create_queue",
                lambda *_: mq._message_queues[100],
            ),
            patch.object(message_routing, "enqueue_content_message", AsyncMock()),
        ):
            hui.return_value = True
            await asyncio.wait_for(
                message_routing.handle_new_message(
                    _make_msg(
                        text="?",
                        content_type="tool_use",
                        tool_name="AskUserQuestion",
                        tool_use_id="t1",
                    ),
                    client,
                ),
                timeout=2.0,
            )
            hui.assert_called_once()
    finally:
        mq._window_unfinished.clear()
        mq._window_drained_events.clear()
        # The deliberately never-settled foreign task would otherwise
        # stall the shutdown drain for the full 10 s default.
        await mq.shutdown_workers(drain_timeout=0.1)


async def test_real_same_window_enqueue_delays_the_keyboard(monkeypatch) -> None:
    """Wired regression cover (issue #432): the question's OWN window gates.

    Deleting the _track_window_put call inside enqueue_content_message
    leaves every other test green and regresses to an instant keyboard
    overtaking same-window queued content; this fails in that world.
    """
    from unittest.mock import AsyncMock, MagicMock, patch

    from ccgram.handlers.messaging_pipeline import message_routing
    from tests.ccgram.handlers.messaging_pipeline.test_message_routing import _make_msg

    mq._window_unfinished.clear()
    mq._window_drained_events.clear()
    mq._message_queues.clear()
    mq._queue_workers.clear()
    mq._queue_locks.clear()
    mq._message_queues[100] = asyncio.Queue()
    mq._queue_locks[100] = asyncio.Lock()
    monkeypatch.setattr(mq, "_is_ghost_window_task_at_enqueue", lambda _: False)
    monkeypatch.setattr(mq, "is_window_live", lambda _: True)
    monkeypatch.setattr(mq, "get_or_create_queue", lambda *_: mq._message_queues[100])

    client = MagicMock()
    # Same window as the question, worker pinned away: stays queued.
    landed = await mq.enqueue_content_message(
        client,
        100,
        "@5",
        ["own window work"],
        thread_id=42,
        content_type="text",
    )
    assert landed is True
    try:
        with (
            patch.object(
                message_routing, "handle_interactive_ui", new_callable=AsyncMock
            ) as hui,
            patch.object(
                message_routing,
                "_INTERACTIVE_WINDOW_DRAIN_TIMEOUT_S",
                0.05,
            ),
            patch.object(
                message_routing.session_query,
                "find_users_for_session",
                lambda _sid: [(100, "@5", 42, -100)],
            ),
            patch.object(
                message_routing,
                "get_or_create_queue",
                lambda *_: mq._message_queues[100],
            ),
        ):
            hui.return_value = True
            await asyncio.wait_for(
                message_routing.handle_new_message(
                    _make_msg(
                        text="?",
                        content_type="tool_use",
                        tool_name="AskUserQuestion",
                        tool_use_id="t1",
                    ),
                    client,
                ),
                timeout=2.0,
            )
            # The cap fired: the same-window work never settled.
            hui.assert_called_once()
            assert mq._window_unfinished.get(100, {}).get("@5", 0) == 1
    finally:
        mq._window_unfinished.clear()
        mq._window_drained_events.clear()
        mq._window_underflow_log_last_at.clear()
        await mq.shutdown_workers(drain_timeout=0.1)


async def test_underflow_warning_logs_once_per_cooldown(monkeypatch) -> None:
    """The underflow warning throttles and its stamp ages out (both were
    real defects of this function on this branch, fixed blind)."""
    import time as _time

    from unittest.mock import patch

    mq._window_unfinished.clear()
    mq._window_drained_events.clear()
    mq._window_underflow_log_last_at.clear()

    with patch.object(mq.logger, "warning") as warn:
        mq._track_window_done(100, "@x")  # settle without a put
        mq._track_window_done(100, "@x")  # within cooldown: suppressed
        assert warn.call_count == 1

        real_monotonic = _time.monotonic
        monkeypatch.setattr(_time, "monotonic", lambda: real_monotonic() + 31.0)
        mq._track_window_done(100, "@x")  # aged out: logs again
        assert warn.call_count == 2


async def test_put_in_the_wake_gap_re_parks_the_waiter() -> None:
    """A put between the settle and the waiter's wake must re-park it.

    Reproduces the interleaving the seventh review round drove empirically:
    the done side pops the event before setting it, so the put finds no
    event to clear; without the count re-check the waiter returns with
    the ledger back at 1.
    """
    mq._window_unfinished.clear()
    mq._window_drained_events.clear()

    mq._track_window_put(100, "@5")
    waiter = asyncio.create_task(mq.wait_window_drained(100, "@5"))
    await asyncio.sleep(0.05)  # parked on the event
    # No yield between these two: the wake scheduled by event.set() must
    # not run before the gap put lands, which is the whole interleaving.
    mq._track_window_done(100, "@5")  # event popped, set; wake scheduled
    mq._track_window_put(100, "@5")  # the gap: no event to clear

    await asyncio.sleep(0.05)
    assert not waiter.done(), "the put in the wake gap must re-park the waiter"

    mq._track_window_done(100, "@5")
    await asyncio.wait_for(waiter, timeout=0.5)


async def test_prune_sweep_releases_a_parked_waiter() -> None:
    """Sweeping a pruned alias must wake waiters, not strand them."""
    from ccgram import window_resolver

    mq._window_unfinished.clear()
    mq._window_drained_events.clear()

    mq._track_window_put(100, "@dead")  # phantom on the alias
    waiter = asyncio.create_task(mq.wait_window_drained(100, "@dead"))
    await asyncio.sleep(0.05)
    assert not waiter.done()

    assert mq._discard_pruned_alias_keys in window_resolver._alias_pruned_callbacks
    mq._discard_pruned_alias_keys(["@dead"])

    await asyncio.wait_for(waiter, timeout=0.5)
    assert 100 not in mq._window_unfinished
