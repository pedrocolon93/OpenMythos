"""
The stall watchdog, and specifically its lifetime.

The watchdog's job is to kill a hung run. Its hazard is killing a healthy
one: the watching thread is a daemon, so it outlives the stack that armed it,
and an abandoned watchdog goes on counting from its last beat and then hard-
exits the process. On 2026-11-11 that cost three consecutive 20-minute legs of
a rented H100 -- the OOM retry rebuilt the run in the same container, and each
rebuilt run was killed by the watchdog of the attempt that OOM'd, two seconds
after logging a healthy step.

`os._exit` cannot be tested directly (it would take the test runner with it),
so these tests substitute a recorder at the class's exit seam.
"""

from __future__ import annotations

import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training"))

from common import EXIT_STALLED, Watchdog  # noqa: E402

# Short enough to keep the suite fast, long enough that a loaded CI box does
# not trip it between two adjacent statements.
STALL = 0.4
# The watcher polls at max(5, stall/8) -- floored at 5s for real runs, so a
# test has to drive the poll itself rather than wait for it.
POLL = 0.05


@pytest.fixture
def exits(monkeypatch):
    """Capture exit codes instead of ending the process."""
    recorded: list[int] = []
    monkeypatch.setattr(Watchdog, "_exit", staticmethod(recorded.append))
    monkeypatch.setattr(Watchdog, "_poll_floor", POLL, raising=False)
    yield recorded
    for dog in list(Watchdog._armed):
        dog.stop()


def armed(dog: Watchdog) -> bool:
    return dog in Watchdog._armed


def test_fires_when_the_loop_stops_beating(exits):
    dog = Watchdog(STALL, label="test loop").start()
    assert exits == []
    time.sleep(STALL * 3)
    assert exits == [EXIT_STALLED], "a genuinely stalled loop must be killed"


def test_does_not_fire_while_the_loop_beats(exits):
    dog = Watchdog(STALL, label="test loop").start()
    deadline = time.monotonic() + STALL * 3
    while time.monotonic() < deadline:
        dog.beat()
        time.sleep(POLL)
    dog.stop()
    assert exits == []


def test_stop_disarms(exits):
    dog = Watchdog(STALL, label="test loop").start()
    assert armed(dog)
    dog.stop()
    assert not armed(dog)
    time.sleep(STALL * 3)
    assert exits == [], "a stopped watchdog must never fire"


def test_abandoned_watchdog_kills_the_next_attempt(exits):
    """
    The bug, reproduced: this is what cost three legs of an H100.

    Attempt one arms a watchdog and dies (OOM). Attempt two rebuilds in the
    same process and beats its own watchdog faithfully. Without a disarm, the
    orphan from attempt one still exits the process.
    """
    orphan = Watchdog(STALL, label="attempt one").start()
    orphan.beat()  # ... and then attempt one raises; nothing stops this dog

    live = Watchdog(STALL * 100, label="attempt two")
    # Arm it the way the retry does: through start(), which is where the fix
    # lives. Without the fix, `exits` ends up holding the orphan's kill.
    live.start()
    deadline = time.monotonic() + STALL * 3
    while time.monotonic() < deadline:
        live.beat()
        time.sleep(POLL)

    assert exits == [], "a healthy retry was killed by the previous attempt"
    assert not armed(orphan)
    live.stop()


def test_stop_all_disarms_what_is_armed(exits):
    """What the OOM retry calls, for the case where start() is not reached."""
    dog = Watchdog(STALL, label="attempt one").start()
    dog.beat()
    assert Watchdog.stop_all() == 1
    assert Watchdog._armed == set()
    time.sleep(STALL * 3)
    assert exits == []
    assert Watchdog.stop_all() == 0, "disarming twice must be harmless"


def test_arming_repeatedly_leaves_one_armed(exits):
    """Ten attempts in one container, not ten live watchdogs."""
    for i in range(10):
        Watchdog(STALL * 100, label=f"attempt {i}").start()
    assert len(Watchdog._armed) == 1
    Watchdog.stop_all()


def test_disabled_watchdog_never_arms(exits):
    dog = Watchdog(0).start()
    assert not armed(dog)
    assert dog._thread is None
    time.sleep(STALL * 2)
    assert exits == []


def test_threads_do_not_leak_across_attempts(exits):
    """Ten retries must not leave ten watcher threads behind."""
    before = sum(t.name == "stall-watchdog" for t in threading.enumerate())
    for _ in range(10):
        Watchdog(STALL * 100, label="attempt").start()
    time.sleep(POLL * 4)
    live = [t for t in threading.enumerate()
            if t.name == "stall-watchdog" and t.is_alive()]
    assert len(live) - before <= 1, f"{len(live)} watcher threads still alive"
    Watchdog.stop_all()
