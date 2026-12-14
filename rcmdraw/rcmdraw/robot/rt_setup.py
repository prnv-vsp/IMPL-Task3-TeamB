"""The real-time setup of this PC: check what is applied, run a setup script with root rights (Robot page).

check(): one row per item (kernel, limits, group, CPU governor, the robot core isolated, its interrupts, kernel
parameters waiting for a reboot). ScriptRun: a setup script (setup_realtime.sh, restore_realtime.sh or a
colleague's) run through pkexec, so the system's own password dialog asks; the app never sees the password.
"""
from __future__ import annotations

import getpass
import os
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

from . import system

REPO = Path(__file__).resolve().parents[2]            # rcmdraw/ (setup_realtime.sh, restore_realtime.sh)
SCRIPTS = ("tune_realtime.sh", "setup_realtime.sh", "restore_realtime.sh")
TUNE = REPO / "tune_realtime.sh"           # every session: governor, no CPU sleep, network card, limits, ping


@dataclass
class Item:
    name: str
    ok: bool | None            # None: only information, or not known
    value: str
    hint: str = ""
    optional: bool = False     # the permanent setup (setup_realtime.sh: own core, ...): helps, not needed


def _read(path: Path) -> str:
    try:
        return path.read_text().strip()
    except OSError:
        return ""


def _cpus(text: str) -> set[int]:
    """'0-2,5' -> {0, 1, 2, 5}."""
    out = set()
    for part in filter(None, "".join(text.split()).split(",")):        # no spaces, tabs, newlines
        a, _, b = part.partition("-")
        if a.isdigit() and (not b or b.isdigit()):
            out.update(range(int(a), int(b or a) + 1))
    return out


def _param(cmdline: str, name: str) -> str | None:
    for word in cmdline.split():
        if word.startswith(name + "="):
            return word.split("=", 1)[1]
    return None


def irqs_on(core: int, root: Path = Path("/")) -> list[str]:
    """Device interrupts that may run on `core` (its own per-CPU timer interrupts are not counted)."""
    out = []
    for d in sorted((root / "proc" / "irq").glob("[0-9]*"), key=lambda p: int(p.name)):
        try:
            has_device = any(p.is_dir() for p in d.iterdir())       # a sub-directory per device on this IRQ
        except OSError:
            continue
        if has_device and core in _cpus(_read(d / "smp_affinity_list")):
            out.append(d.name)
    return out


def nic_for(ip: str) -> str | None:
    """The network card the robot at `ip` is reached through."""
    try:
        out = subprocess.run(["ip", "route", "get", ip], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    words = out.split()
    return words[words.index("dev") + 1] if "dev" in words[:-1] else None


def _ethtool(args: list[str]) -> str:
    try:
        return subprocess.run(["ethtool", *args], capture_output=True, text=True, timeout=2).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def nic_irq_cores(nic: str, root: Path = Path("/")) -> dict[str, set[int]]:
    """IRQ number -> the cores its interrupts run on, for every interrupt of the network card `nic`."""
    out = {}
    for line in _read(root / "proc" / "interrupts").splitlines():
        head, _, rest = line.partition(":")
        if head.strip().isdigit() and any(w.rstrip(",").startswith(nic) for w in rest.split()):   # enp88s0-TxRx-0
            irq = head.strip()
            d = root / "proc" / "irq" / irq
            cores = _cpus(_read(d / "effective_affinity_list")) or _cpus(_read(d / "smp_affinity_list"))
            out[irq] = cores
    return out


def nic_items(ip: str, core: int | None = None) -> list[Item]:
    nic = nic_for(ip)
    if not nic or nic == "lo":
        return [Item(f"Network card to the robot ({ip})", None, "no route (robot not connected?)")]
    out = []
    irqs = nic_irq_cores(nic)
    if irqs and core is not None:
        on = sorted(i for i, c in irqs.items() if core in c)
        where = ", ".join(f"IRQ {i}: core {','.join(map(str, sorted(c)))}" for i, c in sorted(irqs.items()))
        out.append(Item(f"{nic}: its interrupts not on the robot core {core}", not on, where,
                        "" if not on else f"they compete with the 1 kHz loop: isolate core {core} "
                                          f"(setup_realtime.sh) or pick another robot core (RCMDRAW_CPU)"))
    rx = next((line.split(":", 1)[1].strip() for line in _ethtool(["-c", nic]).splitlines()
               if line.startswith("rx-usecs:")), "")
    out.append(Item(f"{nic}: every packet at once (rx-usecs 0)", rx == "0" if rx else None, rx or "unknown",
                    "" if rx in ("0", "") else "Tune this PC"))
    eee = _ethtool(["--show-eee", nic]).lower()
    on = "eee status: enabled" in eee
    out.append(Item(f"{nic}: no energy saving (EEE off)", (not on) if eee else None,
                    ("on" if on else "off") if eee else "unknown", "Tune this PC" if on else ""))
    return out


def processes_on(core: int, root: Path = Path("/")) -> list[str]:
    """User programs allowed on `core` (kernel threads, which have no command line, do not count; nor does a
    process pinned to that core alone: the robot process)."""
    out = []
    for d in (root / "proc").glob("[0-9]*"):
        try:
            if not (d / "cmdline").read_bytes():
                continue
            status = (d / "status").read_text()
        except OSError:
            continue
        name, cpus = "", set()
        for line in status.splitlines():
            if line.startswith("Name:"):
                name = line.split(":", 1)[1].strip()
            elif line.startswith("Cpus_allowed_list:"):
                cpus = _cpus(line.split(":", 1)[1])
        if core in cpus and cpus != {core}:
            out.append(name or d.name)
    return sorted(out)


def check(core: int | None = None, root: Path = Path("/"), robot_ip: str | None = None) -> list[Item]:
    """What of the real-time setup this PC has now. root: for tests (a fake / with proc/, sys/, etc/).
    robot_ip: also check the network card the robot is reached through."""
    core = system.pick_core(core) if core is None else core
    items = []
    uname = os.uname().version if root == Path("/") else _read(root / "proc" / "sys" / "kernel" / "version")
    rt = "PREEMPT_RT" in uname
    items.append(Item("Real-time kernel (PREEMPT_RT)", rt, "yes" if rt else "no",
                      "" if rt else "The lab PC's RT kernel: pick it in the boot menu."))

    import resource
    rtprio = resource.getrlimit(resource.RLIMIT_RTPRIO)[0]
    mem = resource.getrlimit(resource.RLIMIT_MEMLOCK)[0]
    relogin = "Tune this PC (sets them on this app; its robot jobs inherit them)"
    items.append(Item("Real-time priority allowed (ulimit -r)", rtprio >= 80, str(rtprio),
                      "" if rtprio >= 80 else relogin))
    unlimited = mem == resource.RLIM_INFINITY
    items.append(Item("Memory lock allowed (ulimit -l)", unlimited,
                      "unlimited" if unlimited else f"{mem // 1024} kB", "" if unlimited else relogin))
    try:
        import grp
        members = grp.getgrnam("realtime").gr_mem
        user = getpass.getuser()
        in_group = user in members
        items.append(Item("User in the group realtime", in_group, user if in_group else f"{user}: no",
                          "" if in_group else "setup_realtime.sh, then log out and in", optional=True))
    except (KeyError, ImportError):
        items.append(Item("User in the group realtime", False, "no group realtime", "setup_realtime.sh",
                          optional=True))

    cpu = root / "sys" / "devices" / "system" / "cpu"
    govs = {}
    for g in sorted(cpu.glob("cpu[0-9]*/cpufreq/scaling_governor")):
        govs[int(g.parts[-3][3:])] = _read(g)
    if govs:
        perf = all(v == "performance" for v in govs.values())
        kinds = sorted(set(govs.values()))
        items.append(Item("CPU governor performance (all cores)", perf, ", ".join(kinds),
                          "" if perf else "Tune this PC"))
    else:
        items.append(Item("CPU governor performance (all cores)", None, "unknown (no cpufreq)"))
    # sleep states (C-states beyond state0): off on the robot core only. All cores awake made the lab PC hit its
    # power limit: the robot core at 3.5 instead of 4.7 GHz, our loop twice as slow (loop benchmark, 14 Dec)
    mine = sorted(cpu.glob(f"cpu{core}/cpuidle/state[1-9]*"))
    on = [s for s in mine if _read(s / "disable") == "0"]
    items.append(Item(f"Robot core {core} never sleeps (C-states off there)", not on if mine else None,
                      "off" if mine and not on else f"{len(on)} of {len(mine)} on" if mine else "unknown",
                      "Tune this PC (every session: they come back at reboot)" if on else ""))
    others = [s for s in cpu.glob("cpu[0-9]*/cpuidle/state[1-9]*") if s.parts[-3] != f"cpu{core}"]
    off = [s for s in others if _read(s / "disable") == "1"]
    items.append(Item("Other cores may sleep (else the CPU throttles)", not off if others else None,
                      "yes" if others and not off else f"{len(off)} of {len(others)} states off" if others else "unknown",
                      "Tune this PC (puts them back) or Undo the tuning" if off else ""))
    service = (root / "etc" / "systemd" / "system" / "multi-user.target.wants" / "cpu-performance.service").exists()
    items.append(Item("Governor kept after reboots (cpu-performance.service)", service, "enabled" if service else "no",
                      optional=True))

    iso = _cpus(_read(cpu / "isolated"))
    items.append(Item(f"Robot core {core} isolated (isolcpus)", core in iso,
                      ", ".join(map(str, sorted(iso))) or "none",
                      "" if core in iso else "setup_realtime.sh, then reboot", optional=True))
    cmdline = _read(root / "proc" / "cmdline")
    for name in ("nohz_full", "rcu_nocbs"):
        v = _param(cmdline, name)
        items.append(Item(f"Kernel parameter {name}", core in _cpus(v or ""), v or "not set", optional=True))
    irqs = irqs_on(core, root)
    items.append(Item(f"No device interrupts on core {core}", not irqs,
                      "none" if not irqs else f"{len(irqs)} (IRQ {', '.join(irqs[:8])}{' …' if len(irqs) > 8 else ''})",
                      "" if not irqs else "Tune this PC"))
    others = processes_on(core, root)
    items.append(Item(f"Core {core} kept free of other processes", not others,
                      "free" if not others else f"{len(others)} processes may run there (e.g. {', '.join(others[:4])})",
                      "" if not others else "Tune this PC"))

    if robot_ip and root == Path("/"):
        items.extend(nic_items(robot_ip, core))
    grub = _read(root / "etc" / "default" / "grub")
    planned = _param(" ".join(line.split("=", 1)[1].strip('"') for line in grub.splitlines()
                              if line.startswith("GRUB_CMDLINE_LINUX_DEFAULT=")), "isolcpus")
    if planned and _param(cmdline, "isolcpus") != planned:
        items.append(Item("Reboot pending", False, f"GRUB has isolcpus={planned}, running kernel not yet",
                          "reboot the PC", optional=True))
    return items


def missing(items: list[Item]) -> list[Item]:
    """What is needed and not applied (the optional permanent setup does not count)."""
    return [i for i in items if i.ok is False and not i.optional]


# ---------------------------------------------------------------- running a script with root rights
def scripts() -> list[Path]:
    """Shell scripts next to the app: setup_realtime.sh / restore_realtime.sh first, then the others (a colleague's
    setup script copied here shows up too)."""
    skip = {"start_rcmdraw.sh", "stop_rcmdraw.sh", "install_launcher.sh", "make_offline_bundle.sh", "setup_pc.sh"}
    found = [REPO / s for s in SCRIPTS if (REPO / s).exists()]
    return found + [p for p in sorted(REPO.glob("*.sh")) if p not in found and p.name not in skip]


def command(script: Path, args: list[str]) -> list[str]:
    """pkexec (the system's password dialog) runs the script as root; SUDO_USER: whose limits / group to set."""
    return ["pkexec", "env", f"SUDO_USER={getpass.getuser()}", "bash", str(script), *args]


@dataclass
class ScriptRun:
    script: str = ""
    lines: list[str] = field(default_factory=list)
    code: int | None = None
    running: bool = False

    def start(self, script: Path, args: list[str] | None = None) -> None:
        if self.running:
            raise RuntimeError("A setup script is already running.")
        if shutil.which("pkexec") is None:
            raise RuntimeError(f"pkexec not found: run it in a terminal:  sudo bash {script}")
        self.script, self.lines, self.code, self.running = str(script), [], None, True
        cmd = command(script, list(args or []))
        threading.Thread(target=self._run, args=(cmd,), daemon=True).start()

    def _run(self, cmd: list[str]) -> None:
        try:
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                  stdin=subprocess.DEVNULL) as p:
                for line in p.stdout:
                    self.lines.append(line.rstrip())
                self.code = p.wait()
            if self.code in (126, 127) and not self.lines:
                self.lines.append("Not run: the password dialog was closed or the password was wrong.")
        except OSError as exc:
            self.lines.append(f"Could not start: {exc}")
            self.code = -1
        finally:
            self.running = False


RUN = ScriptRun()                       # one at a time, for the whole app
