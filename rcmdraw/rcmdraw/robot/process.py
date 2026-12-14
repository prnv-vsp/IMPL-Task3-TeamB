"""Robot jobs in their own process (as in EraseBot).

libfranka raises the control thread to real-time priority; as a thread of the web server that freezes the UI. So
the UI starts

    python -m rcmdraw.robot.process

and talks to it over pipes:
    stdin  : the job (one JSON line), then "stop" to end the motion smoothly
    stdout : "STATUS <json>" ~10 times a second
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
from dataclasses import asdict, replace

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
SWITCH_S = 0.0002            # s: Python hands the GIL back to the 1 kHz loop after this long at the latest (default 5 ms:
                             # the status thread could hold the loop up for 5 ms -> lost packets, reflexes like
                             # communication_constraints_violation or an acceleration discontinuity)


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
        self.name, self._stderr, self._seen = name or job["kind"], [], 0
        log.info("start robot job %s: %s", self.name, json.dumps(job))
        with self._lock:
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
                d["tool_xy_mm"] = tuple(d["tool_xy_mm"]) if d.get("tool_xy_mm") else None
                d["forces"] = [tuple(f) for f in d.get("forces", [])]
                d["trace"] = [[tuple(p) for p in seg] for seg in d.get("trace", [])]
                new = RunStatus(**d)
                with self._lock:
                    old_state, self._status = self._status.state, new
                for text in new.log[self._seen:]:
                    (log.error if text.startswith("Traceback") else log.info)("[%s] %s", self.name, text)
                self._seen = len(new.log)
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
            return replace(self._status, log=list(self._status.log), forces=list(self._status.forces))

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
    from rcmdraw.robot.jobs import JOBS
    from rcmdraw.version import code_version
    job = json.loads(sys.stdin.readline())
    lock = threading.Lock()
    status = RunStatus(state="running", message="connecting to the robot")
    stop = threading.Event()

    def update(**kw):
        with lock:
            for k, v in kw.items():
                setattr(status, k, v)

    def log(text):
        with lock:
            status.log.append(text)

    def send():
        with lock:
            text = json.dumps(asdict(status), default=float)
        sys.stdout.write(f"STATUS {text}\n")
        sys.stdout.flush()

    def reporter():
        while True:
            send()
            time.sleep(STATUS_EVERY_S)

    def listen():
        for line in sys.stdin:
            if line.strip() == "stop":
                stop.set()
        stop.set()                                     # the UI went away: end the motion smoothly

    core = system.pick_core(job.get("cpu_core"))
    pinned = system.pin(core)
    facts, warnings = system.report(core)
    log(f"code: {code_version()}")
    log(f"robot process: {_realtime()}, {pinned}; PC: " + ", ".join(facts))
    for w in warnings:
        log(f"WARNING: {w}")
    threading.Thread(target=reporter, daemon=True).start()
    threading.Thread(target=listen, daemon=True).start()
    sys.setswitchinterval(SWITCH_S)
    gc.collect()
    gc.freeze()                                        # what exists now is never scanned again
    gc.disable()                                       # no collector pauses in the 1 kHz loop (it makes no cycles;
                                                       # reference counting frees the per-tick objects)
    try:
        if job.get("kind") not in JOBS:
            raise ValueError(f"Unknown job {job.get('kind')!r}.")
        JOBS[job["kind"]](job, update, log, stop)       # the 1 kHz loop, in this process's main thread
    except Exception as exc:
        log(traceback.format_exc())
        update(state="error", message=f"{type(exc).__name__}: {exc}")
    finally:
        gc.enable()
    with lock:
        if status.state == "running":
            status.state = "done"
    send()


if __name__ == "__main__":
    main()
