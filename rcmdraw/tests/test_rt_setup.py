"""Real-time setup checks (on a fake file system) and running a setup script through pkexec."""
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rcmdraw.robot import rt_setup  # noqa: E402


def fake_pc(root: Path, isolated="2", governors=("performance",) * 4, cmdline="", grub="", irq_cpus=None):
    cpu = root / "sys" / "devices" / "system" / "cpu"
    for i, g in enumerate(governors):
        (cpu / f"cpu{i}" / "cpufreq").mkdir(parents=True)
        (cpu / f"cpu{i}" / "cpufreq" / "scaling_governor").write_text(g + "\n")
    (cpu / "isolated").write_text(isolated + "\n")
    (root / "proc").mkdir()
    (root / "proc" / "cmdline").write_text(cmdline + "\n")
    for n, cpus in (irq_cpus or {}).items():                  # IRQ n with a device, allowed on these cores
        (root / "proc" / "irq" / str(n) / "eth0").mkdir(parents=True)
        (root / "proc" / "irq" / str(n) / "smp_affinity_list").write_text(cpus + "\n")
    (root / "etc" / "default").mkdir(parents=True)
    (root / "etc" / "default" / "grub").write_text(grub)


def by_name(items):
    return {i.name: i for i in items}


class CheckTests(unittest.TestCase):
    def test_a_set_up_pc(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_pc(root, cmdline="BOOT_IMAGE=x quiet isolcpus=2 nohz_full=2 rcu_nocbs=2 irqaffinity=0,1,3",
                    grub='GRUB_CMDLINE_LINUX_DEFAULT="quiet isolcpus=2 nohz_full=2 rcu_nocbs=2"\n',
                    irq_cpus={16: "0-1,3", 27: "3"})
            (root / "etc" / "systemd" / "system" / "multi-user.target.wants").mkdir(parents=True)
            (root / "etc" / "systemd" / "system" / "multi-user.target.wants" / "cpu-performance.service").touch()
            items = by_name(rt_setup.check(2, root))
        self.assertTrue(items["Robot core 2 isolated (isolcpus)"].ok)
        self.assertTrue(items["CPU governor performance (all cores)"].ok)
        self.assertTrue(items["Governor kept after reboots (cpu-performance.service)"].ok)
        self.assertTrue(items["Kernel parameter nohz_full"].ok)
        self.assertTrue(items["Kernel parameter rcu_nocbs"].ok)
        self.assertTrue(items["No device interrupts on core 2"].ok)
        self.assertNotIn("Reboot pending", items)

    def test_a_pc_before_the_reboot(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            fake_pc(root, isolated="", governors=("performance", "powersave", "performance", "performance"),
                    cmdline="BOOT_IMAGE=x quiet", grub='GRUB_CMDLINE_LINUX_DEFAULT="quiet isolcpus=2"\n',
                    irq_cpus={16: "0-3", 27: "0"})
            items = by_name(rt_setup.check(2, root))
        self.assertFalse(items["Robot core 2 isolated (isolcpus)"].ok)
        self.assertFalse(items["CPU governor performance (all cores)"].ok)
        self.assertIn("powersave", items["CPU governor performance (all cores)"].value)
        self.assertFalse(items["No device interrupts on core 2"].ok)
        self.assertIn("IRQ 16", items["No device interrupts on core 2"].value)
        self.assertFalse(items["Reboot pending"].ok)

    def test_network_card_interrupts(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "proc").mkdir()
            (root / "proc" / "interrupts").write_text(
                "           CPU0       CPU1       CPU2       CPU3\n"
                " 130:          0          0       5000          0  IR-PCI-MSIX-0000:58:00.0    0-edge      enp88s0\n"
                " 131:       4000          0          0          0  IR-PCI-MSIX-0000:58:00.0    1-edge      enp88s0-TxRx-0\n"
                " 140:          9          0          0          0  IR-PCI-MSI    0-edge      enp1s0\n"
                "NMI:          0          0          0          0   Non-maskable interrupts\n")
            for irq, cores in (("130", "2"), ("131", "0"), ("140", "1")):
                (root / "proc" / "irq" / irq).mkdir(parents=True)
                (root / "proc" / "irq" / irq / "effective_affinity_list").write_text(cores + "\n")
            self.assertEqual(rt_setup.nic_irq_cores("enp88s0", root), {"130": {2}, "131": {0}})

    def test_other_processes_on_the_robot_core(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for pid, name, cpus, cmd in (("10", "streamlit", "0-1,3", b"python\0"), ("11", "firefox", "0-7", b"ff\0"),
                                         ("12", "robot", "2", b"python\0"), ("13", "kworker/2:1", "2-3", b"")):
                (root / "proc" / pid).mkdir(parents=True)
                (root / "proc" / pid / "cmdline").write_bytes(cmd)
                (root / "proc" / pid / "status").write_text(f"Name:\t{name}\nCpus_allowed_list:\t{cpus}\n")
            self.assertEqual(rt_setup.processes_on(2, root), ["firefox"])   # not: off it, the robot, kernel threads

    def test_cpu_lists(self):
        self.assertEqual(rt_setup._cpus("0-2,5"), {0, 1, 2, 5})
        self.assertEqual(rt_setup._cpus("\t0-7\n"), set(range(8)))
        self.assertEqual(rt_setup._cpus(""), set())


class ScriptRunTests(unittest.TestCase):
    def test_runs_through_pkexec_and_collects_the_output(self):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d) / "setup.sh"
            script.write_text("echo one; echo two $1\n")
            calls = []
            import subprocess
            real_popen = subprocess.Popen

            def popen(cmd, **kw):                        # pkexec env SUDO_USER=.. bash <script> args: run it plain
                calls.append(cmd)
                return real_popen(cmd[cmd.index("bash"):], **kw)
            run = rt_setup.ScriptRun()
            with mock.patch.object(rt_setup.shutil, "which", return_value="/usr/bin/pkexec"), \
                    mock.patch.object(rt_setup.subprocess, "Popen", side_effect=popen):
                run.start(script, ["2"])
                for _ in range(100):
                    if not run.running:
                        break
                    time.sleep(0.02)
        self.assertEqual(calls[0][:2], ["pkexec", "env"])
        self.assertTrue(calls[0][2].startswith("SUDO_USER="))
        self.assertEqual(run.code, 0)
        self.assertEqual(run.lines, ["one", "two 2"])

    def test_without_pkexec_it_says_what_to_type(self):
        with mock.patch.object(rt_setup.shutil, "which", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "sudo bash"):
                rt_setup.ScriptRun().start(Path("/x/setup.sh"))


if __name__ == "__main__":
    unittest.main()
