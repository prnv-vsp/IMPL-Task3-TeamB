"""The drawing projected into the camera image: the board middle seen straight ahead lands in the image centre,
the strokes are drawn, points behind the camera are left out."""
import sys
import unittest
from pathlib import Path

import numpy as np

from rcmdraw.board import BoardGeometry
from rcmdraw.drawing.strokes import Stroke
from rcmdraw.vision.overlay import draw, project
sys.path.insert(0, str(Path(__file__).parent))
from test_handeye import K, look_at                                       # noqa: E402


class OverlayTests(unittest.TestCase):
    def setUp(self):
        T = np.eye(4)
        T[:3, 3] = [0.3, -0.15, 0.0]
        mc = {0: [0.3, -0.15, 0], 1: [0.75, -0.15, 0], 2: [0.75, 0.15, 0], 3: [0.3, 0.15, 0]}
        self.board = BoardGeometry(width_mm=450, height_mm=300, T_base_drawing=T, marker_centres_base=mc)
        self.mid = self.board.to_base(225, 150)
        self.T_bc = look_at(self.mid + [-0.05, 0.0, 0.6], self.mid, 0.0)

    def test_projection(self):
        uv, front = project([self.mid, self.mid + [0, 0, 1.0]], K, None, self.T_bc)
        self.assertTrue(np.allclose(uv[0], [640, 360], atol=0.5))
        self.assertEqual(front.tolist(), [True, False])                   # 1 m up: behind the camera

    def test_draw(self):
        img = np.full((720, 1280, 3), 230, np.uint8)
        out, inside = draw(img, K, None, self.T_bc, self.board, [Stroke(points=[(200, 150), (250, 150)])],
                           (225, 150), 150, self.mid + [0, 0, 0.22])
        self.assertEqual(inside, 2)
        self.assertGreater(int((out != img).any(2).sum()), 1000)
        self.assertTrue((img == 230).all())                               # the input is not changed


if __name__ == "__main__":
    unittest.main()
