#!/usr/bin/env bash
# Tunes this PC for the FR3's 1 kHz loop, for this session (all of it resets at reboot): the settings of a
# colleague's start-realtime.sh. The Robot page runs it as root (pkexec); by hand:
#   sudo ./tune_realtime.sh [ROBOT_IP] [APP_PID] [CORE]   # APP_PID: the running app (gets memlock / rtprio limits)
#                                                         # CORE: the robot core (default 2), kept free
#   sudo ./tune_realtime.sh --undo                   # the values from before the last run
# Run it with the robot idle: the network link may drop for a moment.
#   - CPU governor performance on every core
#   - no CPU sleep states on the robot core (waking from one made the robot's answers late). Only there: with
#     all cores awake the lab PC hit its power limit, the robot core ran at 3.5 instead of 4.7 GHz and our loop
#     needed twice as long per tick (loop benchmark, 14 Dec); the other cores may sleep
#   - the robot's network card hands over every packet at once (rx-usecs 0), no energy saving (EEE off)
#   - memlock unlimited, rtprio 99 for the app (its robot process inherits them)
#   - the robot core to itself, without a reboot: every other process and every device interrupt moved to the
#     other cores (new processes inherit that); only the robot process pins itself there
#   - then a ping test to the robot: 1000 packets at 1 kHz (want: 0 % loss, max about 0.4 ms)
[ "$(id -u)" -eq 0 ] || { echo "Run as root: sudo ./tune_realtime.sh"; exit 1; }
SAVE=/var/backups/rcmdraw-realtime/session-before
GOVS=/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor
# CPU sleep states deeper than state0 (POLL): what `cpupower idle-set -D 0` switches off, written directly
# (cpupower is missing for the lab PC's realtime kernel: linux-tools-...-realtime not installed)
SLEEP=/sys/devices/system/cpu/cpu*/cpuidle/state[1-9]*/disable

if [ "$1" = "--undo" ]; then
    [ -d "$SAVE" ] || { echo "Nothing saved ($SAVE)"; exit 1; }
    while read -r g v; do echo "$v" > "$g" 2>/dev/null; done < "$SAVE/governors"
    if [ -f "$SAVE/cstates" ]; then
        while read -r f v; do echo "$v" > "$f" 2>/dev/null; done < "$SAVE/cstates"
        echo "CPU sleep states: as before"
    fi
    ALL="0-$(( $(nproc --all) - 1 ))"
    for p in /proc/[0-9]*; do taskset -apc "$ALL" "${p#/proc/}" > /dev/null 2>&1; done
    if [ -f "$SAVE/irqs" ]; then
        while read -r f v; do echo "$v" > "$f" 2>/dev/null; done < "$SAVE/irqs"
    fi
    systemctl start irqbalance 2>/dev/null
    echo "Processes and interrupts: on all cores again"
    if [ -f "$SAVE/nic" ]; then
        read -r NIC RX EEE < "$SAVE/nic"
        [ -n "$RX" ] && ethtool -C "$NIC" rx-usecs "$RX" 2>/dev/null && echo "$NIC: rx-usecs $RX again"
        [ "$EEE" = on ] && ethtool --set-eee "$NIC" eee on 2>/dev/null && echo "$NIC: EEE on again"
    fi
    echo "Governors: $(sort -u $GOVS | paste -sd, -)  (limits of the app: as before after restarting it)"
    exit 0
fi

ROBOT="${1:-172.16.0.2}"
APP_PID="$2"
CORE="${3:-2}"
LAST=$(( $(nproc --all) - 1 ))
OTHERS=$(seq 0 "$LAST" | grep -vx "$CORE" | paste -sd, -)
NIC=$(ip route get "$ROBOT" 2>/dev/null | sed -n 's/.* dev \([^ ]*\).*/\1/p')

# ---------------------------------------------------------------- what the PC has now (for --undo)
BOOT=$(cat /proc/sys/kernel/random/boot_id)
[ -d "$SAVE" ] && [ "$(cat "$SAVE/boot_id" 2>/dev/null)" != "$BOOT" ] && rm -rf "$SAVE"   # saved before a reboot
if [ ! -d "$SAVE" ]; then                       # the first run of this boot: the PC's own values
    mkdir -p "$SAVE"
    for g in $GOVS; do echo "$g $(cat "$g")"; done > "$SAVE/governors"
    if [ -n "$NIC" ]; then
        RX=$(ethtool -c "$NIC" 2>/dev/null | sed -n 's/^rx-usecs:[[:space:]]*\([0-9]*\).*/\1/p')
        EEE=$(ethtool --show-eee "$NIC" 2>/dev/null | grep -qi "EEE status:[[:space:]]*enabled" && echo on || echo off)
        echo "$NIC $RX $EEE" > "$SAVE/nic"
    fi
    echo "Saved the values from before: $SAVE  (undo: sudo ./tune_realtime.sh --undo)"
fi
echo "$BOOT" > "$SAVE/boot_id"
if [ ! -f "$SAVE/cstates" ]; then               # (also for a save of this boot from before this was added)
    for f in $SLEEP; do [ -f "$f" ] && echo "$f $(cat "$f")"; done > "$SAVE/cstates"
fi
if [ ! -f "$SAVE/irqs" ]; then
    for f in /proc/irq/[0-9]*/smp_affinity_list; do echo "$f $(cat "$f")"; done > "$SAVE/irqs"
fi

# ---------------------------------------------------------------- tune
echo performance | tee $GOVS > /dev/null
N=0; FAIL=0
for f in /sys/devices/system/cpu/cpu$CORE/cpuidle/state[1-9]*/disable; do
    [ -f "$f" ] || continue
    echo 1 > "$f" 2>/dev/null && N=$((N + 1)) || FAIL=$((FAIL + 1))
done
[ "$N" -gt 0 ] && echo "CPU sleep states: off on core $CORE ($N states$([ "$FAIL" -gt 0 ] && echo ", $FAIL not settable"))" \
    || echo "WARNING: no CPU sleep states found on core $CORE (/sys/devices/system/cpu/cpu$CORE/cpuidle)"
# the other cores: as before the first tuning (an earlier version switched sleep off on all of them)
if [ -f "$SAVE/cstates" ]; then
    while read -r f v; do
        case "$f" in /sys/devices/system/cpu/cpu$CORE/*) ;; *) echo "$v" > "$f" 2>/dev/null ;; esac
    done < "$SAVE/cstates"
    echo "CPU sleep states on the other cores: as before (they may sleep: the robot core keeps its full clock)"
fi
if [ -n "$NIC" ]; then
    E=$(ethtool -C "$NIC" rx-usecs 0 2>&1) && echo "$NIC: rx-usecs 0" \
        || echo "$NIC: rx-usecs not settable (${E:-no message}; the driver may not support it: fine)"
    E=$(ethtool --set-eee "$NIC" eee off 2>&1) && echo "$NIC: EEE off" \
        || echo "$NIC: EEE not settable (${E:-no message}; often: the card has no EEE: fine)"
else
    echo "WARNING: no network route to the robot at $ROBOT (cable? IP?): network card not tuned"
fi
if [ -n "$APP_PID" ]; then
    prlimit --pid "$APP_PID" --memlock=unlimited:unlimited --rtprio=99:99 \
        && echo "App (pid $APP_PID): memlock unlimited, rtprio 99" || echo "WARNING: prlimit on pid $APP_PID failed"
fi
# The robot core to itself: irqbalance would move interrupts back, so it pauses until --undo or a reboot.
systemctl stop irqbalance 2>/dev/null
MOVED=0; KEPT=0
for f in /proc/irq/[0-9]*/smp_affinity_list; do
    echo "$OTHERS" > "$f" 2>/dev/null && MOVED=$((MOVED + 1)) || KEPT=$((KEPT + 1))
done
echo "Interrupts: $MOVED moved off core $CORE ($KEPT fixed to a core, e.g. per-CPU timers: they stay)"
N=0
for p in /proc/[0-9]*; do
    pid=${p#/proc/}
    taskset -apc "$OTHERS" "$pid" > /dev/null 2>&1 && N=$((N + 1))
done
echo "Processes: $N moved off core $CORE (kernel threads bound to a core stay); the robot process pins itself there"
echo "Governor: $(sort -u $GOVS | paste -sd, -)  (want: performance)"

if [ -n "$NIC" ]; then
    sleep 3                                    # the link may have dropped (ethtool)
    echo "Robot ping on $NIC (want: 0% loss, max about 0.4 ms):"
    ping "$ROBOT" -i 0.001 -c 1000 -s 1200 -q | tail -2
fi
