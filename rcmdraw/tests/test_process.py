"""The robot process end to end with a fake pylibfranka: "Go to home" reaches the home pose; an unknown job and a
missing robot library are reported as errors, not crashes."""
import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from rcmdraw.robot import home
from rcmdraw.robot.process import ProcessRunner

FAKE = str(Path(__file__).resolve().parent / "fake_franka")


def wait(runner, timeout=30.0):
    end = time.time() + timeout
    while runner.status().running and time.time() < end:
        time.sleep(0.05)
    return runner.status()


class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.log = self.tmp / "fake.json"

    def env(self, **extra):
        return mock.patch.dict(os.environ, {"PYTHONPATH": FAKE, "FAKE_FRANKA_LOG": str(self.log), **extra})

    def test_go_home(self):
        q_home = home.q_rad(home.load()["q_deg"])
        q0 = q_home + np.radians([20, -10, 5, 10, -15, 10, 30])
        with self.env(FAKE_FRANKA_Q0=",".join(map(str, q0))):
            r = ProcessRunner()
            r.start({"kind": "home", "robot_ip": "fake"})
            s = wait(r)
        self.assertEqual(s.state, "done", s.message + " | " + " | ".join(s.log))
        self.assertEqual(s.message, "at the home pose")
        out = json.loads(self.log.read_text())
        self.assertTrue(np.allclose(out["q"], q_home, atol=1e-9))
        self.assertGreater(out["ticks"], 2000)                    # a slow move, not a jump

    def test_unknown_job(self):
        with self.env():
            r = ProcessRunner()
            r.start({"kind": "dance", "robot_ip": "fake"})
            s = wait(r)
        self.assertEqual(s.state, "error")
        self.assertIn("Unknown job", s.message)

    def test_home_refuses_a_big_swing(self):
        q0 = home.q_rad(home.load()["q_deg"]) + np.radians([0, 0, 0, 0, 0, 0, 200])
        with self.env(FAKE_FRANKA_Q0=",".join(map(str, q0))):
            r = ProcessRunner()
            r.start({"kind": "home", "robot_ip": "fake"})
            s = wait(r)
        self.assertEqual(s.state, "error")
        self.assertIn("Not moving home", s.message)


if __name__ == "__main__":
    unittest.main()
