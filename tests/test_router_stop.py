"""The router stops when asked, even one that ignores TERM, and the pid file goes only with the process; a router
started from a shell that ignores TERM does not inherit the ignore.
Run: python3 -m unittest discover -s tests"""
import importlib.machinery
import importlib.util
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.argv = ["xeway"]
_loader = importlib.machinery.SourceFileLoader("xeway_cli", str(ROOT / "xeway"))
_spec = importlib.util.spec_from_loader("xeway_cli", _loader)
X = importlib.util.module_from_spec(_spec)
_loader.exec_module(X)

# a stand-in router: its command line ends in "router run", as router_proc checks
IGNORES_TERM = "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"
SLEEPS = "import time; time.sleep(60)"

# what router_run does first, in a child that inherited an ignored TERM from its shell
XEWAY = str(ROOT / "xeway")
RESETS = ("import importlib.machinery, importlib.util, sys, time; sys.argv = ['xeway']; "
          f"ld = importlib.machinery.SourceFileLoader('x', {XEWAY!r}); m = importlib.util.module_from_spec("
          "importlib.util.spec_from_loader('x', ld)); ld.exec_module(m); m.default_signals(); time.sleep(60)")


class RouterStop(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.pid_file = Path(self.tmp.name, "router.pid")
        self.patch = mock.patch.object(X, "ROUTER_PID", self.pid_file)
        self.patch.start()
        self.procs = []

    def tearDown(self):
        for p in self.procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        self.patch.stop()
        self.tmp.cleanup()

    def start(self, code, shell_ignores_term=False):
        argv = [sys.executable, "-c", code, "router", "run"]
        if shell_ignores_term:   # exec keeps the pid, and the ignore crosses it
            argv = ["sh", "-c", 'trap "" TERM; exec "$0" "$@"'] + argv
        p = subprocess.Popen(argv, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.procs.append(p)
        self.pid_file.write_text(f"{p.pid}\n")
        for _ in range(50):                       # until the interpreter is past its start (the handler is set)
            if X.router_proc() is not None:
                break
            time.sleep(0.05)
        time.sleep(0.3)
        return p

    def test_a_router_that_ignores_term_is_killed(self):
        p = self.start(IGNORES_TERM)
        said = []
        self.assertTrue(X.stop_router(say=said.append))
        self.assertIsNotNone(p.wait(timeout=5))
        self.assertEqual(said, ["the router stopped"])
        self.assertFalse(self.pid_file.exists())

    def test_the_pid_file_stays_while_the_router_lives(self):
        p = self.start(SLEEPS)
        said = []
        with mock.patch.object(X, "_alive", lambda proc: True), mock.patch.object(X.os, "kill"):
            self.assertFalse(X.stop_router(say=said.append))
        self.assertTrue(self.pid_file.exists())
        self.assertIn("did not stop", said[0])
        p.kill()

    def test_an_inherited_ignore_is_undone(self):
        p = self.start(SLEEPS, shell_ignores_term=True)   # without the reset: TERM does nothing
        p.terminate()
        with self.assertRaises(subprocess.TimeoutExpired):
            p.wait(timeout=1)
        p.kill()
        p = self.start(RESETS, shell_ignores_term=True)
        time.sleep(1.5)                                    # the module loaded, default_signals run
        p.terminate()
        self.assertEqual(p.wait(timeout=5), -signal.SIGTERM)


if __name__ == "__main__":
    unittest.main()
