"""After a draw or touch job whose plan finished, the robot process drives to the home pose (set in the UI)."""
import os
import sys
import tempfile
import threading
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "fake_franka"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pylibfranka  # noqa: E402  (the fake)

from rcmdraw.contracts import RunStatus  # noqa: E402
from rcmdraw.robot import home, jobs  # noqa: E402


class GoHomeAfterTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_config = home.CONFIG
        home.CONFIG = Path(self.tmp.name) / "robot_home.local.json"
        self.q_home = [10.0, -30.0, 5.0, -120.0, 0.0, 95.0, 40.0]
        home.save(self.q_home, "set in the UI (test)")
        os.environ.pop("FAKE_FRANKA_Q0", None)
        self.robot = pylibfranka.Robot("fake")
        self.status = RunStatus(state="done", message="done", progress=1.0)

    def tearDown(self):
        home.CONFIG = self.old_config
        self.tmp.cleanup()

    def update(self, **kw):
        for k, v in kw.items():
            setattr(self.status, k, v)

    def go(self, job, robot):
        logs = []
        jobs.go_home_after(job, robot, self.update, logs.append, threading.Event(), self.status)
        return logs

    def test_draw_done_goes_to_the_home_pose_from_the_ui(self):
        logs = self.go({"kind": "draw", "robot_ip": "fake"}, self.robot)
        np.testing.assert_allclose(np.degrees(self.robot.q), self.q_home, atol=1e-6)
        self.assertEqual(self.status.state, "done")
        self.assertEqual(self.status.message, "done; back at the home pose")
        self.assertEqual(self.status.progress, 1.0)
        self.assertIn("going to the home pose", logs)

    def test_touch_keeps_its_result(self):
        self.status.message, self.status.touch = "4 points touched", {"names": ["marker 0"]}
        self.go({"kind": "touch_board", "robot_ip": "fake"}, self.robot)
        np.testing.assert_allclose(np.degrees(self.robot.q), self.q_home, atol=1e-6)
        self.assertEqual(self.status.message, "4 points touched; back at the home pose")
        self.assertEqual(self.status.touch, {"names": ["marker 0"]})

    def test_not_after_a_stop_or_a_reflex(self):
        q0 = list(self.robot.q)
        self.status.state, self.status.message = "stopped", "stopped by the user"
        self.go({"kind": "draw", "robot_ip": "fake"}, None)        # the job returns no robot then
        self.assertEqual(self.robot.q, q0)
        self.assertEqual(self.status.message, "stopped by the user")

    def test_not_for_the_home_job_itself_or_when_switched_off(self):
        q0 = list(self.robot.q)
        self.go({"kind": "home", "robot_ip": "fake"}, self.robot)
        self.go({"kind": "draw", "robot_ip": "fake", "home_after": False}, self.robot)
        self.assertEqual(self.robot.q, q0)


if __name__ == "__main__":
    unittest.main()
