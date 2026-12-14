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
        self.assertEqual(out["threads"], 1)                       # no other Python thread during the session

    def test_stop_during_a_move_and_a_big_job(self):
        """Stop reaches the loop without a listener thread (stdin polled in the loop); a big job (a drawing with
        many points) arrives in several pieces."""
        q_home = home.q_rad(home.load()["q_deg"])
        q0 = q_home + np.radians([20, -10, 5, 10, -15, 10, 30])
        with self.env(FAKE_FRANKA_Q0=",".join(map(str, q0)), FAKE_FRANKA_REALTIME="1"):
            r = ProcessRunner()
            r.start({"kind": "home", "robot_ip": "fake", "pad": "x" * 300_000})
            end = time.time() + 20
            while time.time() < end and not 0.1 < r.status().progress < 0.9:
                time.sleep(0.02)
            self.assertTrue(r.status().running, r.status())
            r.stop()
            s = wait(r)
        self.assertEqual(s.state, "stopped", s.message + " | " + " | ".join(s.log))
        self.assertLess(s.progress, 1.0)

    def test_communication_test_holds_still(self):
        with self.env():
            r = ProcessRunner()
            r.start({"kind": "comm_test", "robot_ip": "fake"})
            s = wait(r)
        self.assertEqual(s.state, "done", s.message + " | " + " | ".join(s.log))
        self.assertIn("success rate min 1.00", s.message)
        self.assertIn("fine: the PC and network keep up", s.message)
        out = json.loads(self.log.read_text())
        self.assertTrue(out["held"])                              # it commanded the pose the robot had
        self.assertEqual(out["cart_cmds"], 5000)

    def test_loop_benchmark(self):
        with self.env():
            r = ProcessRunner()
            r.start({"kind": "loop_bench", "robot_ip": "none"})
            s = wait(r, timeout=120)
        self.assertEqual(s.state, "done", s.message + " | " + " | ".join(s.log))
        self.assertIn("position: done, our computing per tick median", s.message)
        self.assertIn("force along the board normal: done", s.message)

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


class WireTests(unittest.TestCase):
    """STATUS messages: the growing lists (log, forces, drawn trace) go as deltas; the UI side rebuilds the same
    status. Sending must stay cheap with a long trace (it holds the GIL: the 1 kHz loop waits meanwhile)."""

    def _send(self, wire, s, ui):
        import json
        from rcmdraw.robot.process import apply
        return apply(ui, json.loads(json.dumps(wire.message(s), default=float)))

    def test_the_ui_gets_the_same_status(self):
        import numpy as np
        from rcmdraw.contracts import RunStatus
        from rcmdraw.robot.process import FORCES_KEEP, Wire
        wire, s, ui = Wire(), RunStatus(state="running"), RunStatus(state="running", log=["start Draw"])
        trace, forces = [], []
        s.trace = trace
        for k in range(40):                                   # 40 messages, 4 strokes
            if k % 10 == 0:
                trace.append([])
            trace[-1].extend((float(k), float(j)) for j in range(30))
            forces.extend((round(k * 0.1 + j * 0.02, 3), np.float64(1.0 + j)) for j in range(5))
            s.forces = list(forces[-300:])
            s.log.append(f"line {k}")
            s.tool_xy_mm, s.progress = (np.float64(k), 2.0), k / 40
            ui = self._send(wire, s, ui)
        self.assertEqual(ui.trace, [[tuple(p) for p in seg] for seg in trace])
        self.assertEqual(ui.log, ["start Draw"] + [f"line {k}" for k in range(40)])
        self.assertEqual(ui.forces, [tuple(map(float, f)) for f in forces][-FORCES_KEEP:])
        self.assertEqual((ui.tool_xy_mm, ui.progress), ((39.0, 2.0), 39 / 40))
        s.forces = [(0.02, 3.0)]                              # a new series (time starts again)
        ui = self._send(wire, s, ui)
        self.assertEqual(ui.forces, [(0.02, 3.0)])

    def test_sending_stays_cheap_with_a_long_trace(self):
        import time
        from rcmdraw.contracts import RunStatus
        from rcmdraw.robot.process import Wire
        wire, s = Wire(), RunStatus(state="running", log=["x" * 200] * 20)
        s.trace = [[(float(i), 1.0) for i in range(3000)]]
        s.forces = [(i * 0.02, 1.0) for i in range(300)]
        wire.message(s)                                       # the first message carries it all once
        worst = 0.0
        for k in range(50):
            s.trace[0].extend((3000.0 + 5 * k + j, 1.0) for j in range(5))
            s.forces = s.forces[5:] + [(6.0 + k * 0.1 + j * 0.02, 1.0) for j in range(5)]
            t0 = time.perf_counter()
            wire.message(s)
            worst = max(worst, time.perf_counter() - t0)
        self.assertLess(worst, 0.001, f"{worst * 1000:.2f} ms with the GIL held (the whole status: 4 ms)")
