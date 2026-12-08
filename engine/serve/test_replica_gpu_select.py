# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""#68: a replica must get a selector for its own card, not one inherited from the server.

The engines and the device tool are mocked: this checks the wiring in start_replicas(), with no GPU.
"""
from __future__ import annotations

import os
import unittest
from unittest import mock

from serve import server

EXE = "/fake/xestrata-engine"
A, B = "0000:05:00.0", "0000:19:00.0"
SELECTOR = {A: "level_zero:0", B: "level_zero:1"}


class LaunchBase(unittest.TestCase):
    def launch(self, groups, envs=None, inherited="level_zero:1", scope_error=None, args=None, extra=None):
        """Start with fake engines; return (result, SystemExit, scoped envs, engine envs, scope calls)."""
        envs = envs or [None] * len(groups)
        cfg = {"args": list(args or []), "replicas": [{"gpus": g, **({"env": e} if e else {})}
                                                    for g, e in zip(groups, envs)], **(extra or {})}

        def scope(exe, env, pci):
            if scope_error:
                raise ValueError(scope_error)
            return dict(env, ONEAPI_DEVICE_SELECTOR=SELECTOR.get(pci, "level_zero:9"), XESTRATA_GPU_PCI=pci)

        def scope_cards(exe, env, pcis):
            return dict(env, ONEAPI_DEVICE_SELECTOR="level_zero:" + ",".join(SELECTOR[p][-1] for p in pcis),
                        XESTRATA_GPU_PCI=pcis[0])

        error = None
        self.arena = mock.Mock(return_value=(None, None, ""))
        self.replica_engine = mock.Mock(return_value="engine")
        with (mock.patch.dict(os.environ, {"ONEAPI_DEVICE_SELECTOR": inherited}, clear=True),
              mock.patch("serve.gpu_select.scope", side_effect=scope) as scope_mock,
              mock.patch("serve.gpu_select.scope_cards", side_effect=scope_cards) as self.cards_mock,
              mock.patch("serve.server.StrataEngine") as engine,
              mock.patch("serve.server.engine_args", return_value=[]),
              mock.patch("serve.server.warn_budget_over_ram"),
              mock.patch("serve.split.arena_path", self.arena),
              mock.patch("serve.replicas.cpu_sets", return_value=None),
              mock.patch("serve.replicas.ReplicaEngine", self.replica_engine)):
            try:
                result = server.start_replicas(cfg, groups, EXE, [], False)
            except SystemExit as e:
                result = None
                error = e
        scoped = {c.args[2]: c.args[1] for c in scope_mock.call_args_list}
        started = {c.kwargs["env"]["XESTRATA_GPU_PCI"]: c.kwargs["env"] for c in engine.call_args_list}
        self.engine_args = {c.kwargs["env"]["XESTRATA_GPU_PCI"]: c for c in engine.call_args_list}
        return result, error, scoped, started, scope_mock


class ReplicaScopeTest(LaunchBase):
    def test_each_replica_is_scoped_to_its_own_card(self):
        result, error, scoped, started, calls = self.launch([[A], [B]])
        self.assertIsNone(error)
        self.assertEqual(result, "engine")
        self.assertEqual(set(scoped), {A, B})                      # both replicas scoped
        for call in calls.call_args_list:
            self.assertEqual(call.args[0], EXE)
            self.assertEqual(call.args[1]["ONEAPI_DEVICE_SELECTOR"], "level_zero:1")   # what the server inherited
        for pci in (A, B):
            self.assertEqual(started[pci]["XESTRATA_GPU_PCI"], pci)
            self.assertEqual(started[pci]["ONEAPI_DEVICE_SELECTOR"], SELECTOR[pci])
            self.assertNotIn("STRATA_GPU_PCI", started[pci])

    def test_an_explicit_replica_selector_is_kept(self):
        _, error, scoped, started, calls = self.launch(
            [[A], [B]], envs=[{"ONEAPI_DEVICE_SELECTOR": "level_zero:0"}, {"ZE_AFFINITY_MASK": "1"}])
        self.assertIsNone(error)
        self.assertEqual(calls.call_count, 0)                      # the config's own selection is not replaced
        self.assertEqual(started[A]["ONEAPI_DEVICE_SELECTOR"], "level_zero:0")
        self.assertEqual(started[B]["ZE_AFFINITY_MASK"], "1")
        self.assertEqual(started[A]["XESTRATA_GPU_PCI"], A)
        self.assertEqual(started[B]["XESTRATA_GPU_PCI"], B)

    def test_a_multi_card_replica_keeps_its_layer_split_visible(self):
        groups = [["0000:03:00.0", "0000:09:00.0"], [A, B]]
        _, error, scoped, started, calls = self.launch(groups)
        self.assertIsNone(error)
        self.assertEqual(calls.call_count, 0)                      # one selector would hide the split's other card
        for first in (groups[0][0], A):
            self.assertEqual(started[first]["ONEAPI_DEVICE_SELECTOR"], "level_zero:1")
            self.assertEqual(started[first]["XESTRATA_GPU_PCI"], first)

    def test_a_selector_error_stops_the_start_with_a_message(self):
        _, error, _, started, _ = self.launch([[A]], scope_error=f"GPU {A}: cannot find one supported backend")
        self.assertIsInstance(error, SystemExit)
        self.assertIn("replica 0 did not start", str(error))
        self.assertIn("cannot find one supported backend", str(error))
        self.assertEqual(started, {})                              # no engine left starting without an error


class TensorPairReplicaTest(LaunchBase):
    """Tensor-parallel replicas: each a pair of cards, scoped to both, its second card the engine's --tp-device."""
    C, D = "0000:21:00.0", "0000:31:00.0"
    TP = ["--native", "half0.gguf", "--tp-device", "0000:19:00.0", "--tp-native", "half1.gguf"]

    def setUp(self):
        SELECTOR.update({self.C: "level_zero:2", self.D: "level_zero:3"})

    def tearDown(self):
        SELECTOR.pop(self.C, None)
        SELECTOR.pop(self.D, None)

    def test_each_pair_is_scoped_to_both_its_cards(self):
        result, error, scoped, started, calls = self.launch(
            [[A, B], [self.C, self.D]], args=self.TP, extra={"env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1"}})
        self.assertIsNone(error)
        self.assertEqual(calls.call_count, 0)                      # no one-card scope for a pair
        self.assertEqual([c.args[2] for c in self.cards_mock.call_args_list], [[A, B], [self.C, self.D]])
        self.assertEqual(started[A]["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,1")
        self.assertEqual(started[self.C]["ONEAPI_DEVICE_SELECTOR"], "level_zero:2,3")
        # no shared expert arena, and the requests running alone decide the route
        self.assertIs(self.arena.call_args.args[1]["shared_arena"], False)
        self.assertEqual(self.replica_engine.call_args.kwargs["load_tokens"], server_rp().TP_LOAD_TOKENS)

    def test_the_pair_config(self):
        rp = server_rp()
        cfg = {"args": list(self.TP), "env": {"ONEAPI_DEVICE_SELECTOR": "level_zero:0,1", "X": "1"},
               "split_pci": ["0000:99:00.0"], "replicas": [{"gpus": [A, B]}, {"gpus": [self.C, self.D]}]}
        self.assertEqual(rp.gpu_groups(cfg), [[A, B], [self.C, self.D]])
        rc = rp.replica_cfg(cfg, 1, [self.C, self.D])
        self.assertEqual(rc["gpu_pci"], self.C)
        self.assertEqual(rc["args"][rc["args"].index("--tp-device") + 1], self.D)
        self.assertNotIn("split_pci", rc)
        self.assertEqual(rc["env"], {"X": "1"})                    # the config-wide selector named one pair
        self.assertEqual(cfg["args"], self.TP)                     # the config itself unchanged
        bad = {**cfg, "replicas": [{"gpus": [A]}, {"gpus": [B, self.C, self.D]}]}
        with self.assertRaises(rp.ReplicaConfigError):
            rp.gpu_groups(bad)


def server_rp():
    from serve import replicas
    return replicas


class ScopeCardsTest(unittest.TestCase):
    ROWS = [{"pci": A, "backend": "Level Zero", "selector_index": 0},
            {"pci": B, "backend": "Level Zero", "selector_index": 1},
            {"pci": "0000:21:00.0", "backend": "Level Zero", "selector_index": 2}]

    def run_scope(self, pcis, listed):
        from serve import gpu_select
        with (mock.patch("serve.gpu_select.selectors", return_value=self.ROWS),
              mock.patch("serve.gpu_select._list", return_value=listed)):
            return gpu_select.scope_cards(EXE, {"ONEAPI_DEVICE_SELECTOR": "level_zero:0", "KEEP": "1"}, pcis)

    def test_a_pair_lists_both_in_backend_order_and_names_its_first(self):
        env = self.run_scope(["0000:21:00.0", A], [{"pci": A}, {"pci": "0000:21:00.0"}])
        self.assertEqual(env["ONEAPI_DEVICE_SELECTOR"], "level_zero:0,2")
        self.assertEqual(env["XESTRATA_GPU_PCI"], "0000:21:00.0")
        self.assertEqual(env["KEEP"], "1")

    def test_a_selector_that_shows_other_cards_is_refused(self):
        with self.assertRaises(ValueError):
            self.run_scope([A, B], [{"pci": A}])


if __name__ == "__main__":
    unittest.main()
