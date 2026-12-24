"""Calibrations: this PC's files load by default (also the older files and the calibration records), one loaded by
hand is used for the session only and is never written along with another save."""
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import streamlit as st
import yaml

from rcmdraw import calibration, config


class CalStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        for obj, name, f in [(config, "SETUP_LOCAL", "rcm_setup.local.yaml"), (config, "HOLE", "hole.local.yaml"),
                             (config, "HOLE_OLD", "hole_calibration.yaml"),
                             (config, "HAND_EYE_RECORD", "hand_eye.local.yaml"),
                             (config, "TCP_RECORD", "tcp_pivot_calibration.local.yaml"),
                             (calibration, "CONFIG", "board.local.yaml"), (calibration, "SHARED_CONFIG", "board.yaml")]:
            p = mock.patch.object(obj, name, self.tmp / f)
            p.start()
            self.addCleanup(p.stop)
        from rcmdraw.ui import cal_store, state
        self.cs, self.state, self.ss = cal_store, state, st.session_state
        self.ss.setup, self.ss.cal_manual = config.load_setup(), {}
        state.reload_calibrations()

    def test_older_files_load(self):
        X = np.eye(4)
        X[:3, 3] = [0.045, -0.03, 0.06]
        (self.tmp / "hand_eye.local.yaml").write_text(yaml.safe_dump({"T_flange_camera": X.tolist(), "stamp": "s"}))
        (self.tmp / "tcp_pivot_calibration.local.yaml").write_text(
            yaml.safe_dump({"pen_length_mm": 287.4, "flange_to_tip_m": [0.0004, -0.0002, 0.2874]}))
        (self.tmp / "hole_calibration.yaml").write_text(yaml.safe_dump({"centre_base_m": [0.5, 0, 0.235]}))
        s = config.load_setup()
        self.assertTrue(np.allclose(config.T_flange_camera(s), X))
        self.assertEqual((s["pen"]["length_mm"], s["pen"]["tip_offset_mm"]), (287.4, [0.4, -0.2]))
        self.assertIsNotNone(config.load_hole(s))
        self.assertIn("hand_eye.local.yaml", self.cs.origin("handeye")[0])

    def test_manual_is_session_only(self):
        Y = np.eye(4)
        Y[:3, 3] = [0.01, 0.02, 0.03]
        self.cs.use_for_session("handeye", "other.yaml", yaml.safe_dump({"T_flange_camera": Y.tolist()}))
        self.assertTrue(np.allclose(config.T_flange_camera(self.ss.setup), Y))
        self.assertIn("by hand", self.cs.origin("handeye")[0])
        self.cs.save_setup_values({"pen": {"shaft_diameter_mm": 18.0}})
        self.assertEqual(yaml.safe_load(config.SETUP_LOCAL.read_text()), {"pen": {"shaft_diameter_mm": 18.0}})
        self.assertTrue(np.allclose(config.T_flange_camera(self.ss.setup), Y))     # still used in the session
        self.cs.back_to_pc("handeye")
        self.assertIsNone(config.T_flange_camera(self.ss.setup))

    def test_save_on_pc_and_bad_files(self):
        self.cs.save_on_pc("tcp", yaml.safe_dump({"pen": {"length_mm": 290.0}}))
        self.assertEqual(yaml.safe_load(config.SETUP_LOCAL.read_text())["pen"]["length_mm"], 290.0)
        hole = yaml.safe_dump({"centre_base_m": [0.5, 0.0, 0.235]})
        self.cs.use_for_session("hole", "h.yaml", hole)
        self.assertFalse(config.HOLE.exists())
        self.cs.save_on_pc("hole", hole)
        self.assertTrue(config.HOLE.exists())
        with self.assertRaises(ValueError):
            self.cs.use_for_session("tcp", "bad.yaml", "length_mm: 5")
        with self.assertRaises(ValueError):
            self.cs.use_for_session("handeye", "bad.yaml", "T_flange_camera: [[2, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]")

    def test_hole_relative_to_the_board(self):
        from rcmdraw.board import BoardGeometry
        text = (Path(__file__).resolve().parents[2] / "hole_calibration" / "examples" / "test_no_stand.yaml").read_text()
        with self.assertRaises(ValueError):                        # needs a board calibration
            self.cs.use_for_session("hole", "test_no_stand.yaml", text)
        T = np.eye(4)
        T[:3, 3] = [0.3, -0.15, 0.01]
        self.ss.board = BoardGeometry(width_mm=450, height_mm=300, T_base_drawing=T)
        self.cs.use_for_session("hole", "test_no_stand.yaml", text)
        self.ss.board = BoardGeometry(width_mm=450, height_mm=300, T_base_drawing=T)
        self.cs.apply_manual_board_hole()
        self.assertTrue(np.allclose(self.ss.hole.centre, [0.3 + 0.225, -0.15 + 0.15, 0.01 + 0.22]))
        self.assertTrue(np.allclose(self.ss.hole.normal, [0, 0, 1]))
        # markers not a rectangle: the hole goes above the mean of their centres, on the board plane
        mc = {0: [0.3, -0.15, 0.012], 1: [0.75, -0.15, 0.008], 2: [0.76, 0.15, 0.012], 3: [0.27, 0.16, 0.008]}
        self.ss.board = BoardGeometry(width_mm=450, height_mm=300, T_base_drawing=T, marker_centres_base=mc)
        self.cs.apply_manual_board_hole()
        mean = np.mean(list(mc.values()), axis=0)
        self.assertTrue(np.allclose(self.ss.hole.centre, [mean[0], mean[1], 0.01 + 0.22]))
        self.assertFalse(config.HOLE.exists())                     # session only


if __name__ == "__main__":
    unittest.main()
