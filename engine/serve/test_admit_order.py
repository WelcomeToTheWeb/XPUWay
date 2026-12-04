# SPDX-FileCopyrightText: 2026 Niko1221 and the Strata contributors
# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later AND MIT
"""serve/test_admit_order.py - XESTRATA_ADMIT_SHORT_FIRST: new requests take the control lines short prompts first
(StrataEngine._take_control / _admit_next; no process, no GPU).

    python -m unittest serve.test_admit_order -v
"""
from __future__ import annotations

import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.server import StrataEngine  # noqa: E402


def engine_without_process(n=2):
    """A StrataEngine with the admission state of a started one and no process: alive() is `e.up`."""
    e = StrataEngine("missing-executable", [], lazy=True)
    e.batch = n
    e.slot_busy = [False] * n
    e.slot_claims, e.slot_releasing, e._orphan_seen = set(), set(), {}
    e.slot_cv = threading.Condition()
    e.waiting, e.admitting, e.wait_lens, e.ctl_epoch = 0, 0, [], 0
    e.ctl = threading.Lock()
    e.gen = 1
    e.up = True
    e.alive = lambda: e.up
    return e


class AdmitOrderTest(unittest.TestCase):
    def setUp(self):
        self.e = engine_without_process(16)
        self.order, self.cancels = [], []
        self.order_lock = threading.Lock()

    def tearDown(self):
        for c in self.cancels:
            c.set()

    def take(self, name, plen, **kw):
        """A request waiting for the control lines; once it has them it notes its name and gives them back."""
        c = threading.Event()
        self.cancels.append(c)

        def go():
            gen = self.e._take_control(c, plen, **kw)
            try:
                while True:
                    next(gen)
            except StopIteration as s:
                if s.value:
                    with self.order_lock:
                        self.order.append(name)
                    time.sleep(0.05)                # its read
                    self.e.ctl.release()
        threading.Thread(target=go, daemon=True).start()

    def until(self, cond, s=5.0):
        end = time.time() + s
        while time.time() < end and not cond():
            time.sleep(0.01)
        self.assertTrue(cond())

    def queue(self, *reqs):
        """While a long read holds the control lines, the requests arrive in this order; then the read ends."""
        self.assertTrue(self.e.ctl.acquire(timeout=1))
        for name, plen in reqs:
            self.take(name, plen, new=True)
            self.until(lambda n=len(self.order) + sum(1 for _ in self.e.wait_lens): self.e.waiting >= 1)
            time.sleep(0.02)                        # (distinct arrival times)
        self.until(lambda: self.e.waiting == len(reqs))
        self.e.ctl.release()
        self.until(lambda: len(self.order) == len(reqs), s=15.0)
        return self.order

    def test_short_first_puts_the_chat_before_the_agent_reads(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            order = self.queue(("agent1", 120000), ("agent2", 190000), ("chat", 500), ("agent3", 150000))
        self.assertEqual(order[0], "chat")
        self.assertEqual(order[1:], ["agent1", "agent2", "agent3"])      # arrival order among the long ones

    def test_a_long_request_that_waited_too_long_goes_first(self):
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 0.2):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("agent", 120000, new=True)
            self.until(lambda: self.e.waiting == 1)
            time.sleep(0.4)                         # past XESTRATA_ADMIT_MAX_WAIT_S
            self.take("chat", 500, new=True)
            self.until(lambda: self.e.waiting == 2)
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 2, s=15.0)
        self.assertEqual(self.order, ["agent", "chat"])

    def test_off_by_default(self):
        self.assertEqual(server.ADMIT_SHORT_FIRST if "XESTRATA_ADMIT_SHORT_FIRST" not in __import__("os").environ
                         else 0, 0)
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 0):
            order = self.queue(("agent1", 120000), ("chat", 500))
        self.assertEqual(sorted(order), ["agent1", "chat"])            # both get their turn, in any order

    def test_a_continuation_is_not_held_back(self):
        """A request already admitted once (new=False: promoted from the solo path) is not part of the order."""
        with mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            self.assertTrue(self.e.ctl.acquire(timeout=1))
            self.take("chat", 500, new=True)
            self.take("continuation", 190000)
            self.until(lambda: self.e.waiting == 2)
            self.e.ctl.release()
            self.until(lambda: len(self.order) == 2, s=15.0)
        self.assertEqual(sorted(self.order), ["chat", "continuation"])


class YieldShortFirstTest(AdmitOrderTest):
    """P3.5e (local patch 2026-11-24): after a read gives way, the shortest request waiting at that moment takes the
    control lines next - not a second long read that was waiting too (the server order race of P3 finding 6a)."""

    def yield_then_release(self, waiters):
        """long0 holds the lines; `waiters` arrive (all first admissions); long0 gives way as generate_batched does:
        snapshot, release, and wait past the epoch to go on."""
        self.assertTrue(self.e.ctl.acquire(timeout=1))
        for name, plen in waiters:
            self.take(name, plen, new=True)
            time.sleep(0.02)
        self.until(lambda: self.e.waiting == len(waiters))
        with self.e.slot_cv:
            self.e.yield_turn = (time.monotonic(), list(self.e.wait_lens)) if server.YIELD_SHORT_FIRST else None
            epoch = self.e.ctl_epoch
        self.e.ctl.release()
        self.take("long0-resume", 31112, after_epoch=epoch)
        self.until(lambda: len(self.order) == len(waiters) + 1, s=15.0)
        return self.order

    def test_the_short_goes_first_after_a_yield(self):
        for _ in range(5):                                   # the race is timing-dependent: repeat it
            self.order.clear()
            with mock.patch.object(server, "YIELD_SHORT_FIRST", True), mock.patch.object(server, "ADMIT_SHORT_FIRST", 0):
                order = self.yield_then_release([("long1", 31112), ("short", 208)])
            self.assertEqual(order[0], "short")
            self.assertEqual(sorted(order[1:]), ["long0-resume", "long1"])

    def test_the_yielder_is_not_starved_and_nothing_deadlocks(self):
        with mock.patch.object(server, "YIELD_SHORT_FIRST", True):
            order = self.yield_then_release([("short", 208)])
        self.assertEqual(order, ["short", "long0-resume"])

    def test_the_turn_lapses(self):
        with mock.patch.object(server, "YIELD_SHORT_FIRST", True), mock.patch.object(server, "YIELD_TURN_MAX_S", 0.0):
            with self.e.slot_cv:
                self.e.yield_turn = (time.monotonic() - 1.0, [[208, time.monotonic(), True, None]])  # gone, stale
                self.assertIsNone(self.e._yield_next())
                self.assertIsNone(self.e.yield_turn)

    def test_off_by_default(self):
        if not ({"STRATA_YIELD_SHORT_FIRST", "XESTRATA_YIELD_SHORT_FIRST"} & set(__import__("os").environ)):
            self.assertFalse(server.YIELD_SHORT_FIRST)
        with mock.patch.object(server, "YIELD_SHORT_FIRST", False):
            order = self.yield_then_release([("long1", 31112), ("short", 208)])
        self.assertEqual(sorted(order), ["long0-resume", "long1", "short"])   # all get a turn, in any order


class YieldDrainTest(YieldShortFirstTest):
    """R-40 (2026-11-28, XESTRATA_YIELD_DRAIN=1): one give-way serves every request under half the read that was
    waiting then, shortest first, before the read goes on - two branches of one conversation both get in on it."""

    READ = 31112

    def drain(self, waiters):
        """As yield_then_release, the turn carrying the read's length (generate_batched's give-way); each request
        holds the lines 0.05 s (take), so the read that waits past the epoch has every chance to win them back."""
        self.assertTrue(self.e.ctl.acquire(timeout=1))
        for name, plen in waiters:
            self.take(name, plen, new=True)
            time.sleep(0.02)
        self.until(lambda: self.e.waiting == len(waiters))
        with self.e.slot_cv:
            self.e.yield_turn = (time.monotonic(), list(self.e.wait_lens), self.READ)
            epoch = self.e.ctl_epoch
        self.e.ctl.release()
        self.take("long0-resume", self.READ, after_epoch=epoch)
        self.until(lambda: len(self.order) == len(waiters) + 1, s=15.0)
        return list(self.order)

    def test_both_branches_go_before_the_read(self):
        for _ in range(5):                                   # timing-dependent: repeat it
            self.order.clear()
            with mock.patch.object(server, "YIELD_SHORT_FIRST", True), mock.patch.object(server, "YIELD_DRAIN", True):
                order = self.drain([("branch2", 35), ("branch1", 33)])
            self.assertEqual(order, ["branch1", "branch2", "long0-resume"])

    def test_a_long_waiter_is_not_drained_in(self):
        """A waiter over half the read is not part of the drain: after the shorts, it and the read race as before."""
        for _ in range(3):
            self.order.clear()
            with mock.patch.object(server, "YIELD_SHORT_FIRST", True), mock.patch.object(server, "YIELD_DRAIN", True):
                order = self.drain([("long1", 20000), ("short2", 300), ("short1", 208)])
            self.assertEqual(order[:2], ["short1", "short2"])
            self.assertEqual(sorted(order[2:]), ["long0-resume", "long1"])

    def test_rest_without_drain_ends_the_turn(self):
        with mock.patch.object(server, "YIELD_DRAIN", False), self.e.slot_cv:
            a, b = [33, time.monotonic(), True, None], [35, time.monotonic(), True, None]
            self.e.yield_turn = (time.monotonic(), [a, b], self.READ)
            self.assertIsNone(self.e._yield_rest(a))
        with mock.patch.object(server, "YIELD_DRAIN", True), self.e.slot_cv:
            self.e.yield_turn = (time.monotonic(), [a, b], self.READ)
            self.assertEqual(self.e._yield_rest(a)[1], [b])
            self.e.yield_turn = (time.monotonic(), [a, b])  # a P3.5e turn (no read length): ends as before
            self.assertIsNone(self.e._yield_rest(a))

    def test_drain_off_by_default(self):
        if not ({"STRATA_YIELD_DRAIN", "XESTRATA_YIELD_DRAIN"} & set(__import__("os").environ)):
            self.assertFalse(server.YIELD_DRAIN)


if __name__ == "__main__":
    unittest.main()
