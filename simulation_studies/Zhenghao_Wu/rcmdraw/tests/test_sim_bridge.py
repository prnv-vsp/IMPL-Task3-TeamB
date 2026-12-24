"""The draw job end to end on the MuJoCo sim (robot IP "sim": simulation/franka_sim/pylibfranka.py): a small cross
below the hole, through the robot process like the app does it. Skipped without mujoco."""
import importlib.util
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from rcmdraw import config
from rcmdraw.drawing.strokes import Stroke
from rcmdraw.robot.jobs import draw_job
from rcmdraw.robot.process import ProcessRunner
from rcmdraw.robot.rcm_plans import RcmSettings


@unittest.skipIf(importlib.util.find_spec("mujoco") is None, "mujoco not installed")
class SimBridgeTests(unittest.TestCase):
    def test_draw_a_cross_through_the_hole(self):
        setup = config.load_setup()
        board, hole = config.sim_board(), config.sim_hole(setup)
        x, y, _ = board.from_base(hole.centre)
        strokes = [Stroke(points=[(x - 20, y), (x + 20, y)]), Stroke(points=[(x, y - 20), (x, y + 20)])]
        job = draw_job(board, hole, strokes, RcmSettings(), config.SIM_PEN_LENGTH, name="sim cross")
        job["robot_ip"] = config.SIM_IP
        with tempfile.TemporaryDirectory() as tmp, mock.patch.dict(os.environ, {
                "SIM_VIEW": "0", "SIM_RESET": "1", "SIM_STATE": str(Path(tmp) / "state.json")}):
            r = ProcessRunner()
            r.start(job, name="Draw sim cross")
            end = time.time() + 600
            while r.status().running and time.time() < end:
                time.sleep(0.5)
            s = r.status()
        self.assertEqual(s.state, "done", s.message + "\n" + "\n".join(s.log[-10:]))
        run = [line for line in s.log if line.startswith("run:")][0]
        rcm_mean = float(run.split("RCM error mean ")[1].split(" mm")[0])
        self.assertLess(rcm_mean, 0.3)
        force = [line for line in s.log if line.startswith("force control:")][0]
        mean_n = float(force.split("mean in contact ")[1].split(" N")[0])
        self.assertAlmostEqual(mean_n, 1.0, delta=0.4)
        path = [line for line in s.log if line.startswith("run log saved: ")][0].split(": ", 1)[1]
        a = np.load(path)
        self.assertGreater(len(a["t"]), 100)
        os.remove(path)


if __name__ == "__main__":
    unittest.main()
