"""draw_cli plans like the Drawing page and refuses a drawing that breaks the limits (no robot needed)."""
from pathlib import Path

import pytest

from rcmdraw.robot import draw_cli

ROOT = Path(__file__).resolve().parents[1]
BOARD = ROOT.parent / "simulation" / "calib" / "board.yaml"


def _hole(tmp_path, height_mm=50.0, diameter_mm=30.0):
    p = tmp_path / "hole.yaml"
    p.write_text(f"centre_on_board_mm: middle\nheight_above_board_mm: {height_mm}\ndiameter_mm: {diameter_mm}\n")
    return str(p)


def _run(tmp_path, diameter):
    return draw_cli.main(["172.16.0.2", "--board", str(BOARD), "--hole", _hole(tmp_path), "--pen-length", "336.3",
                          "--svg", str(ROOT / "svg" / "circle-100mm.svg"), "--diameter", str(diameter), "--plan-only"])


def test_plan_only_ok(tmp_path, capsys):
    assert _run(tmp_path, 50) == 0
    out = capsys.readouterr().out
    assert "plan OK" in out and "336.3 mm flange -> tip" in out and "50.0 mm above the board" in out


def test_too_big_is_refused(tmp_path, capsys):
    with pytest.raises(SystemExit, match="make --diameter smaller"):
        _run(tmp_path, 150)
    assert "tilt" in capsys.readouterr().out


def test_line_plan(tmp_path, capsys):
    assert draw_cli.main(["172.16.0.2", "--board", str(BOARD), "--hole", _hole(tmp_path, height_mm=220.0),
                          "--pen-length", "350", "--line", "30", "--angle", "90", "--control", "position",
                          "--plan-only"]) == 0
    out = capsys.readouterr().out
    assert "a 30 mm line at 90 deg from below the hole" in out and "plan OK" in out


def test_circle_plan(tmp_path, capsys):
    assert draw_cli.main(["172.16.0.2", "--board", str(BOARD), "--hole", _hole(tmp_path, height_mm=220.0),
                          "--pen-length", "350", "--circle", "10", "--control", "position", "--plan-only"]) == 0
    out = capsys.readouterr().out
    assert "a circle of radius 10 mm around the point below the hole" in out and "plan OK" in out
