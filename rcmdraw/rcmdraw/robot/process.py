"""Robot jobs in their own process (as in EraseBot).

libfranka raises the control thread to real-time priority; as a thread of the web server that freezes the UI. So
the UI starts

    python -m rcmdraw.robot.process

and talks to it over pipes:
    stdin  : the job (one JSON line), then "stop" to end the motion smoothly
    stdout : "STATUS <json>" ~10 times a second: the small fields, and of the growing lists (log, forces, drawn
             trace) only what is new (Wire). Serialising the whole status took up to 4 ms with a long trace, all the
             time holding the GIL: the 1 kHz loop answered late, the robot lost packets (reflexes like
             cartesian_motion_generator_joint_acceleration_discontinuity at a smooth command).
A crash of the robot process never takes the UI down; ProcessRunner then reports the last lines of its stderr.
"""
from __future__ import annotations

import gc
import json
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
from dataclasses import fields, replace

from ..contracts import RunStatus

log = logging.getLogger("rcmdraw.robot")
PACKAGE_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SIM_PYLIBFRANKA = os.path.join(os.path.dirname(PACKAGE_ROOT), "simulation", "franka_sim")
SIM_IP = "sim"                         # robot IP that runs the jobs on the MuJoCo sim (simulation/franka_sim)


def job_env(job: dict) -> dict:
    """The robot process's environment: with the robot IP "sim" the sim's pylibfranka comes first."""
    env = dict(os.environ)
    if str(job.get("robot_ip", "")).strip().lower() == SIM_IP:
        env["PYTHONPATH"] = os.pathsep.join(p for p in (SIM_PYLIBFRANKA, env.get("PYTHONPATH", "")) if p)
        if job.get("sim_reset"):
            env["SIM_RESET"] = "1"                     # start upright above the hole, not where the last job ended
    return env


STATUS_EVERY_S = 0.1
FORCES_KEEP = 500             # (t, N) samples the UI keeps for the force plot
GROWING = ("log", "forces", "trace")


class Wire:
    """Robot process side: the STATUS message from a RunStatus, the growing lists as deltas since the last one.
    Called in the job's thread right after writeOnce: only copies what is new (cheap)."""

    def __init__(self):
        self.n_log, self.t_force, self.n_trace = 0, float("-inf"), []

    def message(self, s: RunStatus) -> dict:
        d = {f.name: getattr(s, f.name) for f in fields(RunStatus) if f.name not in GROWING}
        d["log_add"] = list(s.log[self.n_log:])
        self.n_log = len(s.log)
        forces = s.forces
        if forces and forces[-1][0] < self.t_force:                 # a new series (time went back): start over
            d["forces_reset"], self.t_force = True, float("-inf")
        new = [f for f in forces[-FORCES_KEEP:] if f[0] > self.t_force]
        if new:
            self.t_force = new[-1][0]
        d["forces_add"] = new
        add = []
        for i, seg in enumerate(s.trace):
            if i == len(self.n_trace):
                self.n_trace.append(0)
            n = len(seg)
            if n > self.n_trace[i]:
                add.append([i, list(seg[self.n_trace[i]:n])])
                self.n_trace[i] = n
        d["trace_add"] = add
        return d


class StdinStop:
    """The Stop of the robot process, without a thread: is_set() looks at stdin (non-blocking, at most every
    20 ms) for "stop" or the UI going away. Another Python thread would take the GIL in the middle of a tick:
    readOnce() holds the GIL while it waits for the robot, so a waiting thread gets it only after readOnce
    returns, in the loop's time to answer (lost packets: success rate down to 0.2 on the lab PC)."""

    POLL_S = 0.02

    def __init__(self, fd: int):
        self.fd, self._set, self._next, self._buf = fd, False, 0.0, b""

    def set(self) -> None:
        self._set = True

    def is_set(self) -> bool:
        if self._set:
            return True
        now = time.monotonic()
        if now < self._next:
            return False
        self._next = now + self.POLL_S
        import select
        try:
            ready, _, _ = select.select([self.fd], [], [], 0)
            if ready:
                data = os.read(self.fd, 4096)
                if not data:                               # EOF: the UI went away -> end the motion smoothly
                    self._set = True
                self._buf = (self._buf + data)[-64:]
                if b"stop" in self._buf:
                    self._set = True
        except (OSError, ValueError):
            self._set = True
        return self._set


def apply(status: RunStatus, d: dict) -> RunStatus:
    """UI side: a STATUS message onto the last status -> the new status (the lists are new objects)."""
    log_ = status.log + list(d.pop("log_add", []))
    forces = [] if d.pop("forces_reset", False) else list(status.forces)
    forces = (forces + [tuple(f) for f in d.pop("forces_add", [])])[-FORCES_KEEP:]
    trace = [list(seg) for seg in status.trace]
    for i, pts in d.pop("trace_add", []):
        while len(trace) <= i:
            trace.append([])
        trace[i].extend(tuple(p) for p in pts)
    d["tool_xy_mm"] = tuple(d["tool_xy_mm"]) if d.get("tool_xy_mm") else None
    known = {f.name for f in fields(RunStatus)}
    return RunStatus(**{k: v for k, v in d.items() if k in known}, log=log_, forces=forces, trace=trace)


# ---------------------------------------------------------------- UI side
class ProcessRunner:
    backend = "real"

    def __init__(self):
        self._lock = threading.Lock()
        self._status = RunStatus()
        self._proc: subprocess.Popen | None = None
        self._stderr: list[str] = []
        self.name = ""

    def start(self, job: dict, name: str = "") -> None:
        if self.status().running:
            raise RuntimeError("A robot job is already running.")
        from .pose import MONITOR
        proc_ref: list = []                    # the robot accepts one FCI client at a time: the live pose lets go
        if str(job.get("robot_ip", "")).strip() == str(MONITOR.ip or "").strip():   # until the job has ended
            MONITOR.pause_while(lambda: not proc_ref or proc_ref[0].poll() is None)
        self.name, self._stderr = name or job["kind"], []
        log.info("start robot job %s: %s", self.name, json.dumps(job))
        with self._lock:                                   # the robot process' log follows this line
            self._status = RunStatus(state="running", message="starting the robot process", log=[f"start {self.name}"])
        self._proc = subprocess.Popen([sys.executable, "-m", "rcmdraw.robot.process"], cwd=PACKAGE_ROOT,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                      text=True, bufsize=1, env=job_env(job))
        proc_ref.append(self._proc)
        self._proc.stdin.write(json.dumps(job) + "\n")
        self._proc.stdin.flush()
        threading.Thread(target=self._read_stdout, daemon=True).start()
        threading.Thread(target=self._read_stderr, daemon=True).start()

    def _read_stdout(self):
        """STATUS lines -> the status; its new log lines and every other line of output -> the app log."""
        proc, name = self._proc, self.name
        for line in proc.stdout:
            if proc is not self._proc:                   # an older process (its sim viewer still open): ignore it
                continue
            if line.startswith("STATUS "):
                d = json.loads(line[7:])
                added = list(d.get("log_add", []))
                with self._lock:
                    old_state = self._status.state
                    new = self._status = apply(self._status, d)
                for text in added:
                    (log.error if text.startswith("Traceback") else log.info)("[%s] %s", self.name, text)
                if new.state != old_state:
                    (log.error if new.state == "error" else log.info)("[%s] %s: %s", self.name, new.state, new.message)
            elif line.strip():
                log.info("[%s] stdout: %s", self.name, line.rstrip())
        code = proc.wait()
        log.info("[%s] robot process ended (exit code %s)", name, code)
        for pipe in (proc.stdout, proc.stdin):
            try:
                pipe.close()
            except OSError:
                pass
        with self._lock:
            if proc is self._proc and self._status.state == "running":     # ended without a final status
                tail = " | ".join(self._stderr[-3:]) or f"exit code {code}"
                self._status.state, self._status.message = "error", f"robot process ended: {tail}"
                log.error("[%s] %s", self.name, self._status.message)

    def _read_stderr(self):
        proc = self._proc
        for line in proc.stderr:
            self._stderr.append(line.rstrip())
            del self._stderr[:-50]
            if line.strip():
                log.warning("[%s] stderr: %s", self.name, line.rstrip())
        proc.stderr.close()

    def status(self) -> RunStatus:
        with self._lock:
            return replace(self._status, log=list(self._status.log), forces=list(self._status.forces),
                           trace=[list(seg) for seg in self._status.trace])

    def stop(self) -> None:
        p = self._proc
        if p is None or p.poll() is not None:
            return
        log.info("[%s] stop requested", self.name)
        try:
            p.stdin.write("stop\n")
            p.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):          # ValueError: the pipe is already closed
            pass
        threading.Thread(target=self._kill_later, args=(p,), daemon=True).start()

    @staticmethod
    def _kill_later(p, after_s=5.0):
        """If the motion does not end by itself, end the process (libfranka then stops the robot)."""
        try:
            p.wait(timeout=after_s)
        except subprocess.TimeoutExpired:
            p.terminate()


# ---------------------------------------------------------------- robot process side
def _realtime() -> str:
    try:
        os.sched_setscheduler(0, os.SCHED_FIFO, os.sched_param(80))
        return "SCHED_FIFO 80"
    except (PermissionError, AttributeError, OSError) as e:
        return f"normal priority ({type(e).__name__})"


def main():
    sys.path.insert(0, PACKAGE_ROOT)
    logging.basicConfig(stream=sys.stderr, level=logging.INFO,      # -> stderr -> the app log
                        format="%(levelname)s %(name)s: %(message)s")
    for v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(v, "1")                  # tiny matrices: threads only add jitter
    from rcmdraw.robot import system
    from rcmdraw.robot.jobs import JOBS, go_home_after
    from rcmdraw.version import code_version
    buf = b""                                          # the job: the first line on fd 0 (not sys.stdin: StdinStop
    while b"\n" not in buf:                            # reads fd 0 itself; a big job comes in several pieces)
        data = os.read(0, 1 << 16)
        if not data:
            break
        buf += data
    line, _, rest = buf.partition(b"\n")
    job = json.loads(line.decode())
    status = RunStatus(state="running", message="connecting to the robot")
    stop = StdinStop(0)
    stop._buf = rest[-64:]                             # a "stop" sent right after the job
    if b"stop" in stop._buf:
        stop.set()
    wire = Wire()
    last = [0.0]
    # No other Python thread in this process (readOnce holds the GIL, see StdinStop): the status goes out from the
    # job's own thread, in update() / log(), at most every STATUS_EVERY_S. The loops call update() right after
    # writeOnce, so sending (~0.05 ms) uses the time until the next robot message, not the time to answer it.

    def send(force=False):
        now = time.monotonic()
        if not force and now - last[0] < STATUS_EVERY_S:
            return
        last[0] = now
        sys.stdout.write(f"STATUS {json.dumps(wire.message(status), default=float)}\n")
        sys.stdout.flush()

    def update(**kw):
        for k, v in kw.items():
            setattr(status, k, v)
        send(force="state" in kw)                       # a new state (done, error, ...) goes out at once

    def log(text):
        status.log.append(text)
        send()

    core = system.pick_core(job.get("cpu_core"))
    pinned = system.pin(core)
    facts, warnings = system.report(core)
    log(f"code: {code_version()}")
    log(f"robot process: {_realtime()}, {pinned}, {system.lock_memory()}; PC: " + ", ".join(facts))
    for w in warnings:
        log(f"WARNING: {w}")
    gc.collect()
    gc.freeze()                                        # what exists now is never scanned again
    gc.disable()                                       # no collector pauses in the 1 kHz loop (it makes no cycles;
                                                       # reference counting frees the per-tick objects)
    try:
        if job.get("kind") not in JOBS:
            raise ValueError(f"Unknown job {job.get('kind')!r}.")
        robot = JOBS[job["kind"]](job, update, log, stop)   # the 1 kHz loop, in this process's main thread
        go_home_after(job, robot, update, log, stop, status)
    except Exception as exc:
        log(traceback.format_exc())
        update(state="error", message=f"{type(exc).__name__}: {exc}")
    finally:
        gc.enable()
    if status.state == "running":
        status.state = "done"
    send(force=True)


if __name__ == "__main__":
    main()
