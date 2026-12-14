"""The live pose stays connected once Connect was pressed: it reconnects after a lost connection and lets go of the
robot while a robot job runs (one FCI client at a time), then connects again by itself."""
import sys
import threading
import time
import types
import unittest
from unittest import mock

from rcmdraw.robot import pose


class FakeFCI:
    """pylibfranka stand-in: counts open connections; `down` makes connecting and reading fail."""

    def __init__(self):
        self.down = False
        self.open = 0
        self.connects = 0
        self.lock = threading.Lock()
        fci = self

        class Robot:
            def __init__(self, ip, cfg):
                if fci.down:
                    raise RuntimeError("Connection timeout")
                with fci.lock:
                    fci.open += 1
                    fci.connects += 1

            def read_once(self):
                if fci.down:
                    raise RuntimeError("Network: connection lost")
                return "state"

            def __del__(self):
                with fci.lock:
                    fci.open -= 1

        class Gripper:
            def __init__(self, ip):
                raise RuntimeError("no hand")

        self.module = types.SimpleNamespace(Robot=Robot, Gripper=Gripper,
                                            RealtimeConfig=types.SimpleNamespace(kIgnore=0))


def wait_for(cond, timeout=3.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return False


class PoseMonitorTests(unittest.TestCase):
    def setUp(self):
        self.fci = FakeFCI()
        for p in (mock.patch.dict(sys.modules, {"pylibfranka": self.fci.module}),
                  mock.patch.object(pose, "to_pose", lambda raw, width=None: raw),
                  mock.patch.object(pose, "RETRY_S", 0.05)):
            p.start()
            self.addCleanup(p.stop)
        self.m = pose.PoseMonitor()
        self.addCleanup(self.m.stop)

    def test_reconnects_after_a_lost_connection(self):
        self.m.start("172.16.0.2", hz=50)
        self.assertTrue(wait_for(lambda: self.m.pose == "state"))
        self.fci.down = True
        self.assertTrue(wait_for(lambda: self.m.pose is None and self.m.error))
        self.assertIsNone(self.m.raw)                                  # never a stale pose
        self.assertTrue(self.m.running)
        self.fci.down = False
        self.assertTrue(wait_for(lambda: self.m.pose == "state" and self.m.error is None))
        self.assertGreaterEqual(self.fci.connects, 2)

    def test_lets_go_during_a_job_and_comes_back(self):
        self.m.start("172.16.0.2", hz=50)
        self.assertTrue(wait_for(lambda: self.m.pose == "state"))
        job = threading.Event()
        job.set()
        self.m.pause_while(job.is_set)
        self.assertTrue(wait_for(lambda: self.fci.open == 0))           # released for the job
        self.assertTrue(self.m.paused)
        self.assertIsNone(self.m.raw)
        job.clear()                                                    # the job ended
        self.assertTrue(wait_for(lambda: self.m.pose == "state" and not self.m.paused))
        self.assertEqual(self.fci.open, 1)

    def test_disconnect_stays_disconnected(self):
        self.m.start("172.16.0.2", hz=50)
        self.assertTrue(wait_for(lambda: self.m.pose == "state"))
        self.m.stop()
        self.assertFalse(self.m.running)
        self.assertIsNone(self.m.pose)
        self.assertTrue(wait_for(lambda: self.fci.open == 0))


if __name__ == "__main__":
    unittest.main()
