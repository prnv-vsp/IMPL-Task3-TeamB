"""Is this PC ready for the 1 kHz loop? Kernel, real-time permissions, CPU governor, which core the loop runs on.

Yash's bring-up (HANDOFF_robot_bringup.md): on the lab PC the loop broke off with communication_constraints_violation
while the CPU governor was 'powersave' and Linux could put the loop on a slow E-core. With the governor on
'performance' and the robot process pinned to a P-core it ran clean. setup_realtime.sh sets the governor for good.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_CORE = 2            # a P-core on the lab PC (MSI Cubi: CPUs 0-3 = P-cores)
CPU = Path("/sys/devices/system/cpu")


def governor(core: int) -> str | None:
    try:
        return (CPU / f"cpu{core}" / "cpufreq" / "scaling_governor").read_text().strip()
    except OSError:
        return None


def max_khz(core: int) -> int | None:
    try:
        return int((CPU / f"cpu{core}" / "cpufreq" / "cpuinfo_max_freq").read_text())
    except (OSError, ValueError):
        return None


def online() -> list[int]:
    """All cores that are online, also those this process may not use now: tune_realtime.sh moves every process
    (the app too) off the robot core, and the robot process pins itself there anyway."""
    try:
        text = (CPU / "online").read_text().strip()
        out = set()
        for part in text.split(","):
            a, _, b = part.partition("-")
            out.update(range(int(a), int(b or a) + 1))
        return sorted(out)
    except (OSError, ValueError):
        return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else [0]


def fast_cores() -> list[int]:
    """Cores with the highest max clock (the P-cores on a hybrid Intel CPU); all cores if unknown."""
    cores = online()
    clocks = {c: max_khz(c) for c in cores}
    if not any(clocks.values()):
        return cores
    top = max(v for v in clocks.values() if v)
    return [c for c, v in clocks.items() if v and v >= 0.95 * top]


def pick_core(wanted: int | None = None) -> int | None:
    """The core for the robot process: `wanted` (or RCMDRAW_CPU, or 2) if it exists and is a fast core."""
    if not hasattr(os, "sched_getaffinity"):
        return None
    allowed = set(online())
    env = os.environ.get("RCMDRAW_CPU")
    core = wanted if wanted is not None else int(env) if env and env.isdigit() else DEFAULT_CORE
    fast = fast_cores()
    if core not in allowed or core not in fast:
        core = fast[min(2, len(fast) - 1)] if fast else None
    return core


def pin(core: int | None) -> str:
    """Pin this process to `core`. Returns a line for the job log."""
    if core is None:
        return "not pinned to a core"
    try:
        os.sched_setaffinity(0, {core})
        return f"pinned to CPU {core} (governor {governor(core) or '?'}, max {(max_khz(core) or 0) / 1e6:.1f} GHz)"
    except OSError as exc:
        return f"could not pin to CPU {core}: {exc}"


def cpu_now(core: int | None) -> str:
    """The loop core's clock now and the hottest CPU temperature: is the CPU throttling (heat, power limit)?"""
    out = []
    if core is not None:
        try:
            cur = int((CPU / f"cpu{core}" / "cpufreq" / "scaling_cur_freq").read_text())
            top = max_khz(core)
            out.append(f"core {core} at {cur / 1e6:.2f} GHz" + (f" of {top / 1e6:.1f}" if top else ""))
        except (OSError, ValueError):
            pass
    temps = []
    for z in Path("/sys/class/thermal").glob("thermal_zone*"):
        try:
            if (z / "type").read_text().strip() in ("x86_pkg_temp", "TCPU", "coretemp"):
                temps.append(int((z / "temp").read_text()) / 1000)
        except (OSError, ValueError):
            pass
    if temps:
        out.append(f"CPU {max(temps):.0f} °C")
    return ", ".join(out) or "CPU clock / temperature unknown"


def isolated() -> set[int]:
    """Cores the kernel keeps free of other processes (isolcpus, set by setup_realtime.sh)."""
    try:
        text = (CPU / "isolated").read_text().strip()
    except OSError:
        return set()
    out = set()
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out


def lock_memory() -> str:
    """mlockall: all memory of this process stays in RAM, now and later (no page fault stalls the 1 kHz loop).
    Allowed by `memlock unlimited` (setup_realtime.sh). Returns a line for the job log.
    OFF unless RCMDRAW_MLOCK=1: on the lab PC (14 Dec) it doubled the loop's computing time (0.15 -> 0.35 ms) and
    more packets were lost: with MCL_FUTURE every allocation of Python's malloc is faulted in at once."""
    if os.environ.get("RCMDRAW_MLOCK") != "1":
        return "memory not locked (off; RCMDRAW_MLOCK=1 to lock it)"
    import ctypes
    import ctypes.util
    import resource
    MCL_CURRENT, MCL_FUTURE = 1, 2
    if resource.getrlimit(resource.RLIMIT_MEMLOCK)[0] != resource.RLIM_INFINITY:   # a limit: later allocations
        return "memory not locked (memlock limited: sudo ./setup_realtime.sh)"     # could fail -> not at all
    try:
        libc = ctypes.CDLL(ctypes.util.find_library("c") or "libc.so.6", use_errno=True)
        if libc.mlockall(MCL_CURRENT | MCL_FUTURE) == 0:
            return "memory locked"
        return f"memory NOT locked ({os.strerror(ctypes.get_errno())}: ulimit -l too small? sudo ./setup_realtime.sh)"
    except (OSError, AttributeError) as exc:
        return f"memory NOT locked ({exc})"


def report(core: int | None = None) -> tuple[list[str], list[str]]:
    """(facts, warnings) about the real-time setup of this PC, for the UI and the job log."""
    facts, warn = [], []
    rt = "PREEMPT_RT" in os.uname().version
    facts.append(f"kernel {'PREEMPT_RT' if rt else 'not real-time'}")
    if not rt:
        warn.append("No real-time kernel: the 1 kHz loop may break off (use the lab PC).")
    try:
        import resource
        rtprio = resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
    except (ImportError, OSError):
        rtprio = 0
    facts.append(f"rtprio limit {rtprio}")
    try:
        import resource
        mem = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
        facts.append("memlock " + ("unlimited" if mem == resource.RLIM_INFINITY else f"{mem // 1024} kB"))
    except (ImportError, OSError):
        pass
    if rtprio <= 0:
        warn.append("No real-time priority allowed (ulimit -r = 0): run  sudo ./setup_realtime.sh  and log in again.")
    core = pick_core(core) if core is None else core
    gov = governor(core) if core is not None else None
    facts.append(f"loop core {core} ({'governor ' + gov if gov else 'governor unknown'})")
    if gov and gov != "performance":
        warn.append(f"CPU governor on core {core} is '{gov}', not 'performance': the loop can be too slow "
                    "(communication_constraints_violation). Fix for good:  sudo ./setup_realtime.sh")
    iso = isolated()
    facts.append(f"isolated cores {sorted(iso) if iso else 'none'}")
    if core is not None and core not in iso:              # no isolcpus: kept free at runtime (Tune this PC)?
        from .rt_setup import irqs_on, processes_on
        procs, irqs = processes_on(core), irqs_on(core)
        if not procs and not irqs:
            facts.append(f"core {core} kept free (Tune this PC)")
        else:
            warn.append(f"Core {core} is shared: {len(procs)} other programs and {len(irqs)} device interrupts may "
                        f"run on it. Robot page: Tune this PC (until reboot), or sudo ./setup_realtime.sh {core} "
                        "and reboot (for good).")
    fast = fast_cores()
    if core is not None and fast and core not in fast:
        warn.append(f"Core {core} is not one of the fast cores {fast}.")
    return facts, warn
