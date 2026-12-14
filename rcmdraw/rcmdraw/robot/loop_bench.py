"""Loop benchmark, no robot: the drawing loop (run_rcm_plan) against a simulated arm, in the robot process (pinned,
real-time priority), to measure our computing time per tick on this PC. The communication test showed the PC and
network keep up (0.01 ms per tick, success rate ~1) while drawing loses packets with 0.2-0.6 ms per tick: is this
PC's Python / NumPy that much slower than a laptop (0.09 ms), or is it the real robot state (pybind) we read?

Job "loop_bench" (Robot page button); also: python -m rcmdraw.robot.loop_bench
"""
from __future__ import annotations

import platform
import sys
import time

import numpy as np

from ..board import BoardGeometry
from ..drawing.strokes import Stroke
from .pose_runner import as_T
from .rcm import Hole, RcmGeometry
from .rcm_plans import RcmSettings, rcm_strokes_plan
from .rcm_runner import Safety, run_rcm_plan

K_BOARD = 20000.0          # N/m: a stiff board for the simulated arm


class _Dur:
    def to_sec(self):
        return 0.001


class _State:
    pass


class SimArm:
    """Follows the commanded pose exactly; the board (z = 0) pushes back when the tip is below it."""

    def __init__(self, T0):
        self.T, self.ticks = T0.copy(), 0

    def readOnce(self):
        self.ticks += 1
        s = _State()
        s.O_T_EE = self.T.reshape(-1, order="F").tolist()
        s.O_T_EE_c = s.O_T_EE
        s.O_F_ext_hat_K = [0.0, 0.0, K_BOARD * max(0.0, -self.T[2, 3]), 0.0, 0.0, 0.0]
        s.control_command_success_rate = 1.0
        return s, _Dur()

    def writeOnce(self, cmd):
        self.T = as_T(cmd.O_T_EE)


def _setup():
    board = BoardGeometry(width_mm=300, height_mm=300, T_base_drawing=np.eye(4))
    hole = Hole(centre=np.array([0.15, 0.15, 0.22]), diameter=0.021, thickness=0.005, fillet=0.005)
    R0 = np.diag([1.0, -1.0, -1.0])
    geom = RcmGeometry.build(np.eye(4), hole, R0)
    T0 = np.eye(4)
    T0[:3, :3], T0[:3, 3] = R0, [0.15, 0.15, 0.30]
    a = np.linspace(0, 2 * np.pi, 120)
    circle = Stroke(points=[(150 + 40 * np.cos(t), 150 + 40 * np.sin(t)) for t in a])
    return geom, board, T0, R0, [circle]


def robot_state_cost() -> str:
    """What reading the real pylibfranka RobotState costs per tick (the fields the drawing loop reads)."""
    try:
        import pylibfranka as plf
        s = plf.RobotState()
    except Exception as exc:                                     # noqa: BLE001
        return f"real RobotState not measurable ({type(exc).__name__})"
    n = 2000
    t0 = time.perf_counter()
    for _ in range(n):
        s.O_T_EE, s.O_F_ext_hat_K, s.control_command_success_rate
    return f"reading O_T_EE, O_F_ext_hat_K, success rate from a real RobotState: {(time.perf_counter() - t0) / n * 1e6:.1f} µs"


def bench() -> list[str]:
    geom, board, T0, R0, strokes = _setup()
    out = [f"Python {platform.python_version()}, NumPy {np.__version__}"]
    for name, push, along in (("position", None, "pen"), ("force along the board normal", 1.0, "normal")):
        rs = RcmSettings(speed=0.03, depth=0.0001 if push else 0.0)
        plan = rcm_strokes_plan(geom, board, strokes, T0[:3, 3], R0, rs)
        arm = SimArm(T0)
        reason, log, _ = run_rcm_plan(lambda: arm, plan, lambda: False, push, Safety(rcm_gain=0.0),
                                      force_gain=0.001 if push else None, force_along=along)
        L = np.asarray(list(log.last))
        calc = L[:, 18] * 1000
        out.append(f"{name}: {reason}, our computing per tick median {np.median(calc):.3f} ms, "
                   f"99 % {np.percentile(calc, 99):.3f} ms, max {calc.max():.3f} ms (last {len(calc)} ticks)")
    out.append(robot_state_cost())
    return out


def run_loop_bench(job: dict, update, log, stop) -> None:
    import os

    from . import system
    update(message="loop benchmark: the drawing loop against a simulated arm (the robot is not used)")
    lines = bench()
    cores = os.sched_getaffinity(0) if hasattr(os, "sched_getaffinity") else set()
    lines.append(system.cpu_now(next(iter(cores)) if len(cores) == 1 else None))
    for line in lines:
        log(line)
    update(state="done", progress=1.0, message="loop benchmark: " + " | ".join(lines))


if __name__ == "__main__":
    print("\n".join(bench()), file=sys.stdout)
