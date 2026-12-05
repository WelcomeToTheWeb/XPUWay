# SPDX-FileCopyrightText: 2026 MistVVK and the XeStrata contributors
# SPDX-License-Identifier: LGPL-3.0-or-later
"""serve/xpu_stats.py: the xpumd exposition's parsing and the layer split's card roles."""
import json
import os
import tempfile
import unittest
from unittest import mock

from serve import xpu_stats

TEXT = """# HELP hw_gpu_info x
hw_gpu_info{hw_model="Intel(R) Arc(TM) Pro B70 Graphics",pci_bdf="0000:03:00.0",pci_device_id="e223",pci_lanes="16",pci_link_gen="5"} 1
hw_gpu_info{hw_model="Intel(R) Arc(TM) Pro B70 Graphics",pci_bdf="0000:07:00.0",pci_device_id="e223",pci_lanes="16",pci_link_gen="5"} 1
hw_gpu_utilization_ratio{hw_gpu_task="all",pci_bdf="0000:03:00.0"} 0.5
hw_gpu_utilization_ratio{hw_gpu_task="compute-all",pci_bdf="0000:03:00.0"} 0.25
hw_gpu_utilization_ratio{hw_gpu_task="compute-single",pci_bdf="0000:03:00.0"} 0.9
hw_memory_usage_bytes{pci_bdf="0000:03:00.0"} 1073741824
hw_memory_size_bytes{hw_memory_type="gddr6",pci_bdf="0000:03:00.0"} 34242297856
hw_power_watts{hw_sensor_location="card",pci_bdf="0000:03:00.0"} 120.04
hw_power_watts{hw_sensor_location="gpu",pci_bdf="0000:03:00.0"} 0
hw_power_watts{hw_sensor_location="card",pci_bdf="0000:07:00.0"} 3694169653.8
hw_temperature_celsius{hw_sensor_location="gpu",pci_bdf="0000:03:00.0",statistic="max"} 61
hw_temperature_celsius{hw_sensor_location="memory",pci_bdf="0000:03:00.0",statistic="max"} 70
hw_frequency_hertz{aggregation="avg",hw_frequency_domain="gpu",pci_bdf="0000:03:00.0"} 2.4e+09
hw_frequency_limit_hertz{hw_frequency_domain="gpu",hw_limit_type="max",pci_bdf="0000:03:00.0"} 2.8e+09
hw_status{hw_state="power_limit",hw_type="frequency",pci_bdf="0000:07:00.0"} 1
hw_status{hw_state="ok",hw_type="frequency",pci_bdf="0000:03:00.0"} 1
"""


class _Resp:
    def __init__(self, body):
        self.body = body.encode()

    def read(self):
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class XpumdTest(unittest.TestCase):
    def test_parse(self):
        with mock.patch("urllib.request.urlopen", return_value=_Resp(TEXT)):
            cards = xpu_stats.from_xpumd("http://x/metrics")
        self.assertEqual(sorted(cards), ["0000:03:00.0", "0000:07:00.0"])
        c = cards["0000:03:00.0"]
        self.assertEqual(c["name"], "Arc Pro B70")
        self.assertEqual((c["link_max_gen"], c["link_max_width"]), (5, 16))   # the card's capability, not its link
        self.assertNotIn("link_gen", c)
        self.assertEqual((c["busy"], c["compute"]), (50.0, 25.0))   # the -single tasks are not the card's figure
        self.assertEqual(c["mem_used"], 1073741824)
        self.assertEqual(c["power"], 120.0)
        self.assertEqual((c["temp"], c["mem_temp"]), (61, 70))
        self.assertEqual((c["freq"], c["freq_max"]), (2400, 2800))
        self.assertNotIn("throttle", c)
        self.assertEqual(cards["0000:07:00.0"]["throttle"], "power_limit")
        self.assertNotIn("power", cards["0000:07:00.0"])   # an energy counter that wrapped, not power

    def test_unreachable(self):
        with mock.patch("urllib.request.urlopen", side_effect=OSError("refused")):
            self.assertIsNone(xpu_stats.from_xpumd("http://x/metrics"))


class LinkTest(unittest.TestCase):
    """A card behind its own switch in a Gen4 x4 slot: the root port's link is the one that counts."""

    def test_slot_limits_the_card(self):
        with tempfile.TemporaryDirectory() as d:
            sysdev = os.path.join(d, "sys/devices/pci0000:00")
            chain = [("0000:00:06.0", "16.0 GT/s PCIe", 4, "16.0 GT/s PCIe", 4),      # the board's root port
                     ("0000:05:00.0", "16.0 GT/s PCIe", 4, "32.0 GT/s PCIe", 16),     # the card's switch, upstream
                     ("0000:06:01.0", "2.5 GT/s PCIe", 1, "2.5 GT/s PCIe", 1),        # its virtual downstream port
                     ("0000:07:00.0", "2.5 GT/s PCIe", 1, "2.5 GT/s PCIe", 1)]        # the GPU function
            p = sysdev
            for bdf, cs, cw, ms, mw in chain:
                p = os.path.join(p, bdf)
                os.makedirs(p)
                for name, v in (("current_link_speed", cs), ("current_link_width", cw), ("max_link_speed", ms),
                                ("max_link_width", mw)):
                    with open(os.path.join(p, name), "w") as f:
                        f.write(f"{v}\n")
            devs = os.path.join(d, "bus")
            os.makedirs(devs)
            os.symlink(p, os.path.join(devs, "0000:07:00.0"))
            info = xpu_stats.link_info("0000:07:00.0", devs)
        self.assertEqual((info["link_gen"], info["link_width"], info["link_gbps"]), (4, 4, 7.9))
        self.assertEqual((info["link_max_gen"], info["link_max_width"]), (5, 16))
        self.assertEqual((info["link_slot_gen"], info["link_slot_width"], info["link_root"]), (4, 4, "0000:00:06.0"))


class RolesTest(unittest.TestCase):
    def cfg(self, args):
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump({"args": args}, f)
        f.close()
        self.addCleanup(os.unlink, f.name)
        return f.name

    def test_layer_split(self):
        path = self.cfg(["--layer-split", "24", "--split-device", "0000:07:00.0"])
        roles = xpu_stats.layer_roles(path, None, ["0000:03:00.0", "0000:07:00.0"])
        self.assertEqual(roles["0000:03:00.0"]["layers"], "0-23")
        self.assertEqual(roles["0000:07:00.0"]["layers"], "24-end")

    def test_split_device_first_in_order(self):
        path = self.cfg(["--layer-split", "10", "--split-device", "03:00.0"])
        roles = xpu_stats.layer_roles(path, None, ["0000:03:00.0", "0000:07:00.0"])
        self.assertEqual(roles["0000:07:00.0"]["layers"], "0-9")
        self.assertEqual(roles["0000:03:00.0"]["layers"], "10-end")

    def test_one_card(self):
        path = self.cfg(["--max-context", "8192"])
        self.assertEqual(xpu_stats.layer_roles(path, None, ["0000:03:00.0", "0000:07:00.0"]),
                         {"0000:03:00.0": {"role": "text", "layers": "all"}})
        self.assertEqual(xpu_stats.layer_roles(None, None, ["0000:03:00.0"]), {})

    def test_config_names_its_card(self):
        # a one-card config on the second card (gpu_pci): that card is the text model's, not the first one
        f = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False)
        json.dump({"args": [], "gpu_pci": "07:00.0"}, f)
        f.close()
        self.addCleanup(os.unlink, f.name)
        self.assertEqual(xpu_stats.layer_roles(f.name, None, ["0000:03:00.0", "0000:07:00.0"]),
                         {"0000:07:00.0": {"role": "text", "layers": "all"}})


class IntegratedTest(unittest.TestCase):
    """The processor's own graphics (on the PCI root itself) beside cards behind PCIe ports: not the text model's
    first card by guess, and left out of the list while it runs nothing of the server's; alone, it stays."""

    IGPU, CARD = "0000:00:02.0", "0000:03:00.0"

    def setUp(self):
        d = tempfile.mkdtemp()
        self.addCleanup(__import__("shutil").rmtree, d)
        os.makedirs(os.path.join(d, "pci0000:00", self.IGPU))
        os.makedirs(os.path.join(d, "pci0000:00", "0000:00:01.0", self.CARD))
        self.root = os.path.join(d, "devices")
        os.makedirs(self.root)
        os.symlink(os.path.join(d, "pci0000:00", self.IGPU), os.path.join(self.root, self.IGPU))
        os.symlink(os.path.join(d, "pci0000:00", "0000:00:01.0", self.CARD), os.path.join(self.root, self.CARD))
        real = xpu_stats.integrated
        patcher = mock.patch.object(xpu_stats, "integrated", lambda pci, root=self.root: real(pci, root))
        patcher.start()
        self.addCleanup(patcher.stop)

    def snapshot(self, pcis, config=None):
        s = xpu_stats.Sampler()
        s.last, s.thread = ("sysfs", {p: {"pci": p} for p in pcis}), object()   # no sampling thread in a test
        return [c["pci"] for c in s.snapshot(config)["cards"]]

    def test_which_is_which(self):
        self.assertTrue(xpu_stats.integrated(self.IGPU))
        self.assertFalse(xpu_stats.integrated(self.CARD))

    def test_not_the_first_card_by_guess(self):
        self.assertEqual(xpu_stats.layer_roles(RolesTest.cfg(self, []), None, [self.IGPU, self.CARD]),
                         {self.CARD: {"role": "text", "layers": "all"}})

    def test_left_out_beside_cards_kept_alone(self):
        self.assertEqual(self.snapshot([self.IGPU, self.CARD]), [self.CARD])
        self.assertEqual(self.snapshot([self.IGPU]), [self.IGPU])


class SamplerTest(unittest.TestCase):
    def test_history_and_rates(self):
        s = xpu_stats.Sampler()
        readings = iter([{"0000:03:00.0": {"pci": "0000:03:00.0", "busy": 10.0, "_rx": 0.0, "_tx": 0.0}},
                         {"0000:03:00.0": {"pci": "0000:03:00.0", "busy": 30.0, "_rx": 2e6, "_tx": 1e6}}])
        clock = iter([100.0, 102.0])
        with mock.patch.object(xpu_stats, "from_xpumd", side_effect=lambda: next(readings)), \
             mock.patch("time.monotonic", side_effect=lambda: next(clock)):
            s._sample()
            s._sample()
        self.assertEqual(s.hist["0000:03:00.0"]["busy"], [10.0, 30.0])
        source, cards = s.last
        self.assertEqual(source, "xpumd")
        self.assertEqual((cards["0000:03:00.0"]["pcie_rx"], cards["0000:03:00.0"]["pcie_tx"]), (1e6, 5e5))
        self.assertNotIn("_rx", cards["0000:03:00.0"])


class InfoTest(unittest.TestCase):
    def test_buildinfo(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(xpu_stats.xpuway_info(d)["version"], None)
            with open(os.path.join(d, "BUILDINFO"), "w") as f:
                f.write("release:      xpuway-r5 (2026-11-26T10:31:07-05:00)\nengine:       7b65\n"
                        "engine says:  xestrata xe0.2.20-1\n")
            info = xpu_stats.xpuway_info(d)
        self.assertEqual(info, {"name": "XPUWay", "release": "xpuway-r5", "version": "r5",
                                "built": "2026-11-26T10:31:07-05:00", "engine": "xe0.2.20-1"})

    def test_version_from_xpuway(self):
        # xpuway passes its own version when it starts the server; it wins over the release's name
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {"XESTRATA_XPUWAY_VERSION": "1.0.1"}):
            self.assertEqual(xpu_stats.xpuway_info(d)["version"], "1.0.1")
            with open(os.path.join(d, "BUILDINFO"), "w") as f:
                f.write("release:      xpuway-r12-qwen4 (2026-12-04T08:46:26-05:00)\n")
            self.assertEqual(xpu_stats.xpuway_info(d)["version"], "1.0.1")


if __name__ == "__main__":
    unittest.main()
