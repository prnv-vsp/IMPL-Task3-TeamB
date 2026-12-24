"""Everything printed or logged reaches the log the UI shows: print(), logging with tracebacks, crashes in threads,
and the robot process (its log lines, its traceback, its stderr)."""
import logging
import os
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from rcmdraw import logs
from rcmdraw.robot import home
from rcmdraw.robot.process import ProcessRunner

FAKE = str(Path(__file__).resolve().parent / "fake_franka")


def wait_for(pred, timeout=20.0):
    end = time.time() + timeout
    while not pred() and time.time() < end:
        time.sleep(0.05)
    return pred()


class LogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        logs.setup()

    def setUp(self):
        self.start = logs.last_n()

    def new(self, level="DEBUG"):
        return [e for e in logs.entries(level) if e.n > self.start]

    def test_print_reaches_the_log(self):
        print("hello from a print()")
        self.assertTrue(any(e.text == "hello from a print()" and e.source == "stdout" for e in self.new()))

    def test_logging_with_traceback(self):
        try:
            raise ValueError("broken calibration file")
        except ValueError as exc:
            logging.getLogger("rcmdraw.test").error("loading failed", exc_info=exc)
        e = [e for e in self.new("ERROR") if e.source == "rcmdraw.test"][0]
        self.assertIn("loading failed", e.text)
        self.assertIn("Traceback", e.text)
        self.assertIn("ValueError: broken calibration file", e.text)

    def test_thread_crash(self):
        t = threading.Thread(target=lambda: 1 / 0, name="worker-x")
        t.start()
        t.join()
        e = [e for e in self.new("ERROR") if e.source == "rcmdraw.thread"]
        self.assertTrue(e and "worker-x" in e[0].text and "ZeroDivisionError" in e[0].text)

    def test_filter_and_count(self):
        logging.getLogger("rcmdraw.camera").warning("no camera found")
        self.assertTrue(logs.entries("WARNING", "camera"))
        self.assertFalse([e for e in logs.entries("ERROR", "no camera found")])
        self.assertIn("no camera found", logs.text("WARNING", "camera"))

    def test_robot_process_output(self):
        """A job that fails in the robot process: its log lines, the traceback and the error state are in the log."""
        q0 = home.q_rad(home.load()["q_deg"]) + np.radians([0, 0, 0, 0, 0, 0, 200])     # home refuses this
        with mock.patch.dict(os.environ, {"PYTHONPATH": FAKE, "FAKE_FRANKA_Q0": ",".join(map(str, q0))}):
            r = ProcessRunner()
            r.start({"kind": "home", "robot_ip": "fake"}, name="Go to home")
            self.assertTrue(wait_for(lambda: not r.status().running))
        self.assertTrue(wait_for(lambda: any("robot process ended" in e.text for e in self.new())))
        robot = [e for e in self.new() if e.source == "rcmdraw.robot"]
        text = "\n".join(e.text for e in robot)
        self.assertIn("start robot job Go to home", text)
        self.assertIn("robot process: ", text)                     # a log line from inside the process
        self.assertIn("Traceback", text)                            # the job's traceback
        self.assertIn("Not moving home", text)
        self.assertTrue(any(e.level == "ERROR" and "error: RuntimeError" in e.text for e in robot))

    def test_file(self):
        logging.getLogger("rcmdraw.test").info("written to the file too")
        for h in logging.getLogger().handlers:
            h.flush()
        self.assertIn("written to the file too", logs.LOG_FILE.read_text())


if __name__ == "__main__":
    unittest.main()
