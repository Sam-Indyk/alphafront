"""The supervisor and the sizing rule, without the engine."""
import sys
import tempfile
import unittest
from pathlib import Path

from alphafront.benchmark import choose_net
from alphafront.launch import keep_running
from alphafront.train import hold, read_config

ROOT = Path(__file__).resolve().parent.parent

# Dies three times, saving each time, then finishes.
CRASHES = """
import sys, pathlib
p = pathlib.Path(sys.argv[1]) / "latest.pt"
n = len(p.read_text()) if p.exists() else 0
p.write_text("x" * (n + 1))
sys.exit(0 if n == 3 else 9)
"""


class Launch(unittest.TestCase):
    def go(self, code, stall=60.0, tries=2):
        with tempfile.TemporaryDirectory() as d:
            cmd = [sys.executable, "-u", "-c", code, d]
            result = keep_running(cmd, Path(d), stall, tries, 0)
            return result, (Path(d) / "launch.log").read_text()

    def test_restarts_while_the_run_makes_progress(self):
        code, log = self.go(CRASHES)
        self.assertEqual((code, log.count("starting\n")), (0, 4))

    def test_gives_up_when_nothing_is_saved(self):
        code, log = self.go("raise SystemExit('bad config')")
        self.assertEqual((code, log.count("bad config")), (1, 2))

    def test_restarts_a_hung_run(self):
        code, log = self.go("import time; print('hi'); time.sleep(60)", stall=1.5)
        self.assertEqual((code, log.count("no output")), (1, 2))

    def test_one_trainer_per_directory(self):
        with tempfile.TemporaryDirectory() as d:
            first = hold(Path(d))
            with self.assertRaises(SystemExit):
                hold(Path(d))
            first.close()
            hold(Path(d)).close()


class Sizing(unittest.TestCase):
    def test_picks_the_biggest_network_that_keeps_up(self):
        nets = {"a": dict(play=100, learn=300, weights=1),
                "b": dict(play=90, learn=120, weights=5),
                "c": dict(play=80, learn=40, weights=9)}
        self.assertEqual(choose_net(nets), "b")
        self.assertEqual(choose_net({"b": dict(play=90, learn=50, weights=5),
                                     "c": nets["c"]}), "b")

    def test_every_config_loads(self):
        for path in (ROOT / "configs").glob("*.json"):
            read_config(str(path), [])


if __name__ == "__main__":
    unittest.main()
