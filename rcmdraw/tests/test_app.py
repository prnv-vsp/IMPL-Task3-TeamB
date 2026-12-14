"""The UI with Streamlit's AppTest: demo setup, calibrated setup, placing a drawing, simulating, the calibration
and robot modes, saving the dimensions. All files go to a temporary folder; the repository's config is not
touched."""
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml
from streamlit.testing.v1 import AppTest

from rcmdraw import calibration, config
from rcmdraw.robot import home
from rcmdraw.drawing import load_svg
from rcmdraw.layout import fit_in_circle

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")
BOARD = {"T_base_drawing": [[1, 0, 0, 0.30], [0, 1, 0, -0.15], [0, 0, 1, 0.01], [0, 0, 0, 1]],
         "marker_centres_base": {0: [0.30, -0.15, 0.01], 1: [0.75, -0.15, 0.01], 2: [0.75, 0.15, 0.01],
                                 3: [0.30, 0.15, 0.01]}}
HOLE = {"centre_base_m": [0.50, 0.0, 0.235], "uncertainty_mm": 1.0, "source": "test"}


class AppTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        patches = [mock.patch.object(config, "SETUP_LOCAL", self.tmp / "rcm_setup.local.yaml"),
                   mock.patch.object(config, "HOLE", self.tmp / "hole_calibration.local.yaml"),
                   mock.patch.object(config, "HOLE_OLD", self.tmp / "hole_calibration.yaml"),
                   mock.patch.object(config, "HAND_EYE_RECORD", self.tmp / "hand_eye.local.yaml"),
                   mock.patch.object(config, "TCP_RECORD", self.tmp / "tcp_pivot_calibration.local.yaml"),
                   mock.patch.object(home, "CONFIG", self.tmp / "robot_home.local.json"),
                   mock.patch.object(calibration, "CONFIG", self.tmp / "board_calibration.local.yaml"),
                   mock.patch.object(calibration, "SHARED_CONFIG", self.tmp / "board_calibration.yaml")]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def calibrate(self):
        calibration.CONFIG.write_text(yaml.safe_dump(BOARD))
        config.HOLE.write_text(yaml.safe_dump(HOLE))

    def run_app(self, mode="Drawing", svg="impl.svg"):
        """svg: the drawing to start with (the tests' numbers are for impl.svg; None: the app's default)."""
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["mode"] = mode
        if svg:
            at.session_state["svg_choice"] = svg
        at.run()
        self.assertEqual([e.value for e in at.exception], [])
        return at

    def metrics(self, at):
        return {m.label: m.value for m in at.metric}

    def button(self, at, label):
        return at.button[[b.label for b in at.button].index(label)]

    def test_the_circle_is_the_default_drawing(self):
        at = self.run_app(svg=None)
        self.assertEqual(at.session_state["svg_choice"], "circle-100mm.svg")
        self.assertEqual(self.metrics(at)["Strokes"], "1")

    def test_another_drawing_after_a_robot_run_shows_up(self):
        """After a draw job (done) the board view shows what the robot drew; picking another drawing shows the new
        plan at once, not only when the next job starts."""
        from rcmdraw.contracts import RunStatus
        from rcmdraw.ui import state as ui_state
        at = self.run_app(svg="circle-100mm.svg")
        R = ui_state.ROBOT
        old = R.name, R._status
        try:
            R.name, R._status = "Draw circle-100mm", RunStatus(state="done", message="done", progress=1.0)
            at.session_state["robot_drawing"] = True
            at.session_state["live_setup"] = ("not used", "not used", at.session_state["planned"][1])   # the circle
            at.selectbox(key="svg_choice").set_value("batman.svg").run()
            self.assertEqual([e.value for e in at.exception], [])     # the old code drew the robot's setup: crashes
            self.assertEqual(self.metrics(at)["Strokes"], "4")
        finally:
            R.name, R._status = old

    def test_demo_setup_plans_impl(self):
        at = self.run_app()
        self.assertTrue(any("Demo setup" in i.value for i in at.info))
        m = self.metrics(at)
        self.assertEqual(m["Strokes"], "6")
        self.assertEqual(m["Max tilt"], "18.8°")
        self.assertTrue(any("inside the limits" in s.value for s in at.success))

    def test_size_shift_and_reset(self):
        at = self.run_app()
        at.slider(key="diameter_mm").set_value(200.0).run()
        self.assertEqual(self.metrics(at)["Max tilt"], "24.4°")
        self.assertTrue(any("gets tight" in w.value for w in at.warning))
        at.slider(key="dx_mm").set_value(60.0).run()
        self.assertTrue(any("outside the drawing circle" in e.value for e in at.error))
        self.button(at, "Centre, default size").click().run()
        self.assertEqual((at.session_state["diameter_mm"], at.session_state["dx_mm"]), (150.0, 0.0))
        self.assertEqual([e.value for e in at.error], [])

    def test_every_sample_svg_plans(self):
        at = self.run_app()
        for f in config.svg_files():
            at.selectbox(key="svg_choice").set_value(f.name).run()
            self.assertEqual([e.value for e in at.exception], [], f.name)
            self.assertEqual([e.value for e in at.error], [], f.name)
            self.assertIn("Strokes", self.metrics(at), f.name)

    def test_dry_run_gap(self):
        at = self.run_app()
        self.assertEqual([n for n in at.number_input if n.key == "dry_gap_mm"], [])   # only with the dry run on
        at.toggle(key="dry_run").set_value(True).run()
        gap = at.number_input(key="dry_gap_mm")
        self.assertEqual(gap.value, 20.0)
        gap.set_value(5.0).run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(at.session_state["dry_gap_mm"], 5.0)

    def test_position_control(self):
        at = self.run_app()
        self.assertEqual(at.session_state["control"], "position")                    # the default
        at.radio(key="control").set_value("impedance").run()
        self.assertEqual([n for n in at.number_input if n.key == "depth_mm"], [])     # only with position control
        self.assertFalse(at.slider(key="force_n").disabled)
        self.assertEqual([r for r in at.radio if r.key == "force_along"], [])     # only with admittance
        at.radio(key="control").set_value("admittance").run()                     # position + force while drawing
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual(at.radio(key="force_along").value, "pen")
        at.radio(key="force_along").set_value("normal").run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertEqual([n for n in at.number_input if n.key == "depth_mm"], [])
        self.assertFalse(at.slider(key="force_n").disabled)
        at.radio(key="control").set_value("position").run()
        depth = at.number_input(key="depth_mm")
        self.assertEqual(depth.value, 0.0)
        self.assertTrue(at.slider(key="force_n").disabled)
        depth.set_value(0.2).run()
        at.number_input(key="depth_right").set_value(0.1).run()
        at.number_input(key="depth_up").set_value(0.1).run()
        from rcmdraw.ui import drawing_page
        with mock.patch.object(drawing_page.st, "session_state", at.session_state):
            rs = drawing_page.settings()
        self.assertAlmostEqual(rs.depth, 0.0002)
        self.assertAlmostEqual(rs.depth_right, 0.01)
        self.assertAlmostEqual(rs.depth_up, 0.01)
        self.assertEqual([e.value for e in at.exception], [])
        self.assertAlmostEqual(at.session_state["depth_mm"], 0.2)

    def test_simulate_and_stop(self):
        at = self.run_app()
        self.button(at, "Simulate").click().run()
        runner = at.session_state["runner"]
        time.sleep(1.0)
        s = runner.status()
        self.assertEqual(s.state, "running")
        self.assertGreater(s.progress, 0.0)
        runner.stop()
        for _ in range(20):
            if not runner.status().running:
                break
            time.sleep(0.05)
        self.assertEqual(runner.status().state, "stopped")
        self.assertTrue(self.button(at, "Draw on the robot").disabled)

    def test_calibrated_setup(self):
        self.calibrate()
        at = self.run_app()
        self.assertFalse(any("Demo setup" in i.value for i in at.info))
        self.assertEqual(self.metrics(at)["Max tilt"], "18.4°")       # 225 mm instead of 220 mm
        at = self.run_app("Calibration")
        self.assertTrue(any("225.0 mm above the board" in c.value for c in at.caption))
        self.assertTrue(any("450.0 × 300.0 mm" in s.value for s in at.success))

    def test_keep_and_back_give_feedback(self):
        """A calibration loaded by hand: "Save it on this PC" and "Back to this PC's calibration" say what they did."""
        from rcmdraw.ui import cal_store
        self.calibrate()
        txt = calibration.CONFIG.read_text()
        for key, words in (("cal_keep_board", "saved on this PC"), ("cal_back_board", "back to this PC's own")):
            at = AppTest.from_file(APP, default_timeout=60)
            at.session_state["mode"] = "Calibration"
            at.session_state["cal_manual"] = {"board": {"name": "other.yaml", "text": txt,
                                                        "values": cal_store.parse("board", txt)}}
            at.run()
            at.button(key=key).click().run()
            self.assertEqual([e.value for e in at.exception], [])
            self.assertTrue(any(words in t.value for t in at.toast), (key, [t.value for t in at.toast]))
            self.assertTrue(any(words in m.value for m in at.success), key)

    def test_save_dimensions_goes_to_local_file(self):
        at = self.run_app("Robot")
        ni = {n.label: n for n in at.number_input}
        ni["Shaft diameter at the hole (mm)"].set_value(12.0)
        ni["Plate thickness (mm)"].set_value(5.0)
        self.button(at, "Save").click().run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertTrue(any("Dimensions saved" in s.value for s in at.success))
        self.assertTrue(any("Dimensions saved" in t.value for t in at.toast))        # seen wherever scrolled to
        self.assertEqual(yaml.safe_load(config.SETUP_LOCAL.read_text())["pen"]["shaft_diameter_mm"], 12.0)
        self.assertTrue(any("allows" in c.value for c in at.caption))
        at.session_state["mode"] = "Drawing"
        at.run()
        self.assertIn("Strokes", self.metrics(at))
        team = config.load_setup(local=self.tmp / "none.yaml")
        self.assertEqual(team["pen"]["shaft_diameter_mm"], 19.0)                     # the team file is kept


    def test_plan_plot(self):
        at = self.run_app()
        self.button(at, "Plot the plan").click().run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertIsNotNone(at.session_state["plan_png"])
        at.toggle(key="dry_run").set_value(True).run()                 # other settings: the plot is stale
        self.assertTrue(any("plot again" in c.value for c in at.caption))

    def test_diagnosis_without_robot(self):
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["mode"] = "Calibration"
        at.session_state["diag_on"] = True
        at.run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertTrue(any("field of view" in c.value or "No camera" in c.value for c in list(at.caption) + list(at.info)))

    def test_touched_board_and_hole(self):
        """Calibration: points touched with the pen (recorded before) fit a plane / a circle and are saved."""
        self.calibrate()
        config.SETUP_LOCAL.write_text(yaml.safe_dump({"pen": {"length_mm": 300.0, "tip_offset_mm": [0.0, 0.0]}}))
        down = np.diag([1.0, -1.0, -1.0])
        t = np.array([0.0, 0.0, 0.3])
        board_pts = [(0.45, -0.05, 0.012), (0.55, -0.05, 0.012), (0.55, 0.05, 0.012), (0.45, 0.05, 0.012)]
        hole_pts = [(0.5 + 0.0155 * np.cos(a), 0.0155 * np.sin(a), 0.24) for a in np.radians([0, 120, 240])]
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["mode"] = "Calibration"
        at.session_state["touch_board"] = [(down, np.array(x) - down @ t) for x in board_pts]
        at.session_state["touch_hole"] = [(down, np.array(x) - down @ t) for x in hole_pts]
        at.run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertTrue(any("Plane through 4 points" in s.value and "+2.0 mm above it" in s.value
                            for s in at.success))
        self.assertTrue(any("Circle through 3 points" in s.value for s in at.success))
        self.button(at, "Save the touched plane").click().run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertTrue(any("Saved" in s.value and "touched by hand at 4 points" in s.value for s in at.success))
        self.assertTrue(any("Touched plane saved" in t.value for t in at.toast))
        self.assertEqual(sum("Touched plane saved" in t.value for t in at.toast), 1)       # once, not twice
        saved = yaml.safe_load(calibration.CONFIG.read_text())
        self.assertIn("touch", saved)
        self.assertAlmostEqual(saved["T_base_drawing"][2][3], 0.012)
        self.button(at, "Save as the hole").click().run()
        self.assertEqual([e.value for e in at.exception], [])
        hole = yaml.safe_load(config.HOLE.read_text())
        self.assertTrue(np.allclose(hole["centre_base_m"], [0.5, 0.0, 0.235]))   # 5 mm below the touched edge
        self.assertTrue(list(self.tmp.glob("hole_calibration.before_*.local.yaml")))

    def test_touch_the_corners_automatically(self):
        """Calibration: the automatic touch needs the robot and the plate off; its result (from the robot process)
        fits a plane that is saved like the hand-touched one."""
        from rcmdraw.contracts import RunStatus
        from rcmdraw.ui import state as ui_state
        self.calibrate()
        config.SETUP_LOCAL.write_text(yaml.safe_dump({"pen": {"length_mm": 300.0, "tip_offset_mm": [0.0, 0.0]}}))
        at = AppTest.from_file(APP, default_timeout=60)
        at.session_state["mode"] = "Calibration"
        at.run()
        self.assertEqual([e.value for e in at.exception], [])
        self.assertTrue(self.button(at, "Touch the 4 corners").disabled)          # no robot, plate not confirmed
        self.assertTrue(any("Points (board mm): marker 0 (" in c.value for c in at.caption))
        at.number_input(key="touch_inset_mm").set_value(50.0).run()
        self.assertEqual([e.value for e in at.exception], [])
        pts = [(0.45, -0.05, 0.012), (0.55, -0.05, 0.012), (0.55, 0.05, 0.012), (0.45, 0.05, 0.012)]
        R = ui_state.ROBOT
        old = R.name, R._status
        R.name = "Touch the board"
        R._status = RunStatus(state="done", message="4 points touched", touch={
            "names": [f"marker {i}" for i in range(4)], "contacts": [list(x) for x in pts],
            "heights_mm": [2.0] * 4, "forces_max": [3.2] * 4, "inset_mm": 50.0, "f_stop": 3.0, "reason": "done"},
            forces=[(0.02 * i, min(0.05 * i, 3.2)) for i in range(100)], force_stop=3.0)
        try:
            at.run()
            self.assertEqual([e.value for e in at.exception], [])
            self.assertTrue(any("Plane through 4 contacts" in i.value for i in at.info))
            self.assertTrue(at.get("vega_lite_chart"))                           # the force plot
            self.button(at, "Save the touched plane").click().run()
            self.assertEqual([e.value for e in at.exception], [])
            self.assertTrue(any("Saved" in s.value and "touched automatically at 4 points" in s.value
                                for s in at.success), [s.value for s in at.success])       # stays in the tab
            self.assertTrue(any("Touched plane saved" in t.value for t in at.toast), [t.value for t in at.toast])
        finally:
            R.name, R._status = old
        saved = yaml.safe_load(calibration.CONFIG.read_text())
        self.assertAlmostEqual(saved["T_base_drawing"][2][3], 0.012)
        self.assertIn("automatically at 4 points 50 mm from the markers' inner corners", saved["touch"]["method"])

    def test_calibration_mode_without_robot_or_camera(self):
        at = self.run_app("Calibration")
        self.assertTrue(any("No camera" in i.value for i in at.info))
        self.assertTrue(self.button(at, "Add view").disabled)          # needs the robot pose
        self.assertTrue(self.button(at, "Calibrate with the camera").disabled)
        self.assertTrue(any("Not calibrated yet" in w.value for w in at.warning))

    def test_real_time_setup_check_and_run(self):
        """Robot page: the checks of this PC, and a setup script run as root (pkexec, here not really)."""
        from unittest import mock
        from rcmdraw.robot import rt_setup
        at = self.run_app("Robot")
        names = [n for df in at.dataframe for n in df.value["Item"]]               # needed + optional checks
        self.assertTrue(any(n.startswith("Robot core") and "never sleeps" in n for n in names), names)
        self.assertIn("Robot core 2 isolated (isolcpus)", names)
        started = []
        with mock.patch.object(rt_setup.RUN, "start", side_effect=lambda p, a: started.append((p, a))):
            self.button(at, "Tune this PC (this session)").click().run()
            self.button(at, "Undo the tuning").click().run()
            at.selectbox(key="rt_script").set_value(str(rt_setup.REPO / "setup_realtime.sh")).run()
            self.assertTrue(any("What runs as root: setup_realtime.sh" in e.label for e in at.expander))
            at.text_input(key="rt_script_args").set_value("2").run()
            self.button(at, "Run as root").click().run()
        import os
        from rcmdraw.robot import system
        core = str(system.pick_core())
        self.assertEqual(started, [(rt_setup.TUNE, ["172.16.0.2", str(os.getpid()), core]), (rt_setup.TUNE, ["--undo"]),
                                   (rt_setup.REPO / "setup_realtime.sh", ["2"])])
        at.selectbox(key="rt_script").set_value("Another script (path) …").run()
        at.text_input(key="rt_script_path").set_value("/no/such/script.sh").run()
        self.button(at, "Run as root").click().run()
        self.assertTrue(any("No script at /no/such/script.sh" in e.value for e in at.error))
        self.assertEqual([e.value for e in at.exception], [])

    def test_robot_mode_home(self):
        at = self.run_app("Robot")
        self.assertFalse(self.button(at, "Go to home").disabled)
        self.assertTrue(self.button(at, "Use the current pose").disabled)
        self.assertIn("Connect", [b.label for b in at.button])

    def test_values_survive_a_mode_switch(self):
        at = self.run_app()
        at.slider(key="diameter_mm").set_value(180.0).run()
        at.selectbox(key="svg_choice").set_value("robot-face.svg").run()
        for mode in ("Calibration", "Robot", "Drawing"):
            at.session_state["mode"] = mode
            at.run()
            self.assertEqual([e.value for e in at.exception], [], mode)
        self.assertEqual(at.session_state["diameter_mm"], 180.0)
        self.assertEqual(at.session_state["svg_choice"], "robot-face.svg")
        self.assertEqual(self.metrics(at)["Strokes"], "6")

    def test_log_panel_and_error_chip(self):
        import logging
        at = self.run_app()
        self.assertTrue(any(e.label.startswith("Log ·") for e in at.expander))
        self.assertNotIn("in the log", " ".join(m.value for m in at.markdown))
        logging.getLogger("rcmdraw.test").error("something broke", exc_info=ValueError("detail"))
        at.run()
        self.assertIn("1 error in the log", " ".join(m.value for m in at.markdown))
        panel = [e for e in at.expander if e.label.startswith("Log ·")][0]
        self.assertIn("1 new error", panel.label)
        self.assertTrue(any("something broke" in c.value for c in at.code))

    def test_mode_chips(self):
        at = self.run_app()
        chips = " ".join(m.value for m in at.markdown)
        self.assertIn("Robot not connected", chips)
        self.assertIn("Hand-eye missing", chips)
        self.assertIn("Board demo", chips)


class RobotStatusTests(unittest.TestCase):
    """The status bar says what the connection really is: live, lost (retrying), no data, job, not connected."""

    def status(self, **monitor):
        import streamlit as st
        from rcmdraw.robot import pose
        from rcmdraw.ui import state
        m = pose.PoseMonitor()
        for k, v in monitor.items():
            setattr(m, k, v)
        with mock.patch.object(pose, "MONITOR", m), \
                mock.patch.object(type(m), "running", property(lambda self: monitor.get("_alive", False))):
            st.session_state.robot_ip = "172.16.0.2"
            return state.robot_status()

    def test_states(self):
        now = time.time()
        self.assertEqual(self.status(), ("Robot not connected", "off"))
        self.assertEqual(self.status(_alive=True, ip="172.16.0.2", pose=object(), stamp=now)[1], "ok")
        self.assertEqual(self.status(_alive=True, error="Network: lost"),
                         ("Robot connection lost: reconnecting", "err"))
        self.assertEqual(self.status(_alive=True, pose=object(), stamp=now - 10)[1], "err")
        self.assertEqual(self.status(_alive=True, paused=True), ("Robot: job running", "ok"))
        self.assertEqual(self.status(_alive=True), ("Robot connecting …", "off"))


class LayoutTests(unittest.TestCase):
    def test_fit_in_circle(self):
        d = load_svg((config.SVG_DIR / "impl.svg").read_bytes())
        p = fit_in_circle(d, (200.0, 150.0), 150.0, 10.0, -5.0)
        self.assertAlmostEqual(np.hypot(p.width, p.height), 150.0, places=6)
        self.assertAlmostEqual(p.x + p.width / 2, 210.0, places=6)
        self.assertAlmostEqual(p.y + p.height / 2, 145.0, places=6)


if __name__ == "__main__":
    unittest.main()
