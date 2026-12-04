# SPDX-FileCopyrightText: 2026 XPUWay
# SPDX-License-Identifier: MIT
"""serve/test_admit_fresh.py - P3.4a STRATA_ADMIT_FRESH=1: a request waits for the control lines by the tokens the
engine will read (its prompt less what a slot holds or the engine parked), not by its whole length (no process, no GPU).

    python -m unittest serve.test_admit_fresh -v
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve.server as server  # noqa: E402
from serve.test_admit_order import AdmitOrderTest, engine_without_process  # noqa: E402

T = server.StrataEngine.TURN_ID


def conv(n, seed=0):
    """A conversation's tokens: n ids that never contain the turn token."""
    return [10 + (seed * 7919 + i) % 1000 for i in range(n)]


class ReadLenTest(unittest.TestCase):
    def setUp(self):
        self.e = engine_without_process(4)
        self.e.slot_held = [[] for _ in range(4)]
        self.e.parked_mirror = []
        self.e.info = {"conversation_cache_mib": 12288, "conversation_cache_slots": 2,
                       "conversation_cache_min_tokens": 4096}

    def test_off_is_the_prompt_length(self):
        self.e.slot_held[0] = conv(100000)
        with mock.patch.object(server, "ADMIT_FRESH", False):
            self.assertEqual(self.e._read_len(conv(100000) + conv(300, 1)), 100300)

    def test_a_continuation_reads_only_its_tail(self):
        self.e.slot_held[2] = conv(100000)
        with mock.patch.object(server, "ADMIT_FRESH", True):
            self.assertEqual(self.e._read_len(conv(100000) + conv(300, 1)), 300)
            self.assertEqual(self.e._read_len(conv(20000, 5)), 20000)          # nothing held for it

    def test_the_turn_checkpoint_counts(self):
        """The next turn re-renders the history but not the reply: it agrees up to the last <|im_start|>."""
        hist = conv(50000) + [T]
        self.e.slot_held[1] = hist + conv(400, 2)                              # + the reply it decoded
        with mock.patch.object(server, "ADMIT_FRESH", True):
            self.assertEqual(self.e._read_len(hist + conv(900, 3)), 900 + 1)   # read from the turn token on

    def test_never_zero(self):
        self.e.slot_held[0] = conv(5000) + [T] + conv(10, 1)
        with mock.patch.object(server, "ADMIT_FRESH", True):
            self.assertGreaterEqual(self.e._read_len(conv(5000) + [T]), 1)

    def test_the_mirror_keeps_what_the_engine_parks(self):
        with mock.patch.object(server, "ADMIT_FRESH", True):
            self.e._mirror_park(conv(3000))                                    # under min_tokens: not parked
            self.assertEqual(self.e.parked_mirror, [])
            a, b, c = conv(8000, 1), conv(9000, 2), conv(10000, 3)
            for x in (a, b, c):
                self.e._mirror_park(x)
            self.assertEqual(self.e.parked_mirror, [b, c])                     # conversation_cache_slots = 2
            self.assertEqual(self.e._read_len(c + conv(200, 9)), 200)
            self.assertEqual(self.e._read_len(a + conv(200, 9)), 8200)         # evicted

    def test_no_mirror_without_a_conversation_cache(self):
        self.e.info = {}
        with mock.patch.object(server, "ADMIT_FRESH", True):
            self.e._mirror_park(conv(8000))
        self.assertEqual(self.e.parked_mirror, [])

    def test_a_solo_request_is_remembered(self):
        """2026-11-27 live finding: a conversation read on the one-at-a-time path is in no slot; its next turn still
        reads only the new part (the engine's solo session / conversation cache holds the start)."""
        hist = conv(31000) + [T]
        with mock.patch.object(server, "ADMIT_FRESH", True):
            self.assertEqual(self.e._read_len(hist + conv(230, 3)), 31000 + 1 + 230)   # unknown before
            self.e._solo_kept(hist + conv(64, 2))                                       # it ended solo
            self.assertEqual(self.e._read_len(hist + conv(230, 3)), 230 + 1)
            self.e._solo_kept(conv(100))                                                # too short to be parked
            self.assertEqual(len(self.e.parked_mirror), 1)

    def test_solo_is_off_with_the_knob(self):
        with mock.patch.object(server, "ADMIT_FRESH", False):
            self.e._solo_kept(conv(31000) + [T] + conv(64, 2))
            self.assertEqual(self.e.parked_mirror, [])

    def test_the_mirror_is_off_with_the_knob(self):
        with mock.patch.object(server, "ADMIT_FRESH", False):
            self.e._mirror_park(conv(8000))
        self.assertEqual(self.e.parked_mirror, [])


class FreshOrderTest(AdmitOrderTest):
    """With STRATA_ADMIT_SHORT_FIRST, a 100 K conversation's follow-up (300 new tokens) goes before a fresh 20 K read."""

    def setUp(self):
        super().setUp()
        self.e.slot_held = [[] for _ in range(16)]
        self.e.parked_mirror = []
        self.e.slot_held[3] = conv(100000)

    def test_a_long_conversations_follow_up_is_short(self):
        follow, fresh = conv(100000) + conv(300, 1), conv(20000, 7)
        with mock.patch.object(server, "ADMIT_FRESH", True), mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), \
                mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            order = self.queue(("agent20k", self.e._read_len(fresh)), ("follow-up", self.e._read_len(follow)))
        self.assertEqual(order, ["follow-up", "agent20k"])

    def test_off_orders_by_the_whole_prompt(self):
        follow, fresh = conv(100000) + conv(300, 1), conv(20000, 7)
        with mock.patch.object(server, "ADMIT_FRESH", False), mock.patch.object(server, "ADMIT_SHORT_FIRST", 8192), \
                mock.patch.object(server, "ADMIT_MAX_WAIT_S", 60.0):
            order = self.queue(("agent20k", self.e._read_len(fresh)), ("follow-up", self.e._read_len(follow)))
        self.assertEqual(order, ["agent20k", "follow-up"])                    # arrival order: neither is short

    def test_a_read_gives_way_to_the_follow_up(self):
        """#656's half rule on read lengths: a 20 K read gives way to a waiting follow-up that reads 300."""
        with mock.patch.object(server, "ADMIT_FRESH", True):
            self.e.YIELD_AFTER_S = 0
            with self.e.slot_cv:
                self.e.wait_lens.append([self.e._read_len(conv(100000) + conv(300, 1)), 0.0, True, None])
            self.assertTrue(self.e._shorter_waiting(self.e._read_len(conv(20000, 7))))
        with mock.patch.object(server, "ADMIT_FRESH", False):
            with self.e.slot_cv:
                self.e.wait_lens[0][0] = 100300
            self.assertFalse(self.e._shorter_waiting(20000))


if __name__ == "__main__":
    unittest.main()
