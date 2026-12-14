#!/usr/bin/env bash
# Tunes this PC for the FR3's 1 kHz loop, for this session (all of it resets at reboot): the settings of a
# colleague's start-realtime.sh. The Robot page runs it as root (pkexec); by hand:
#   sudo ./tune_realtime.sh [ROBOT_IP] [APP_PID]     # APP_PID: the running app (gets memlock / rtprio limits)
#   sudo ./tune_realtime.sh --undo                   # the values from before the last run
# Run it with the robot idle: the network link may drop for a moment.
#   - CPU governor performance on every core
#   - no CPU sleep states (waking from one made the robot's answers late)
#   - the robot's network card hands over every packet at once (rx-usecs 0), no energy saving (EEE off)
#   - memlock unlimited, rtprio 99 for the app (its robot process inherits them)
#   - then a ping test to the robot: 1000 packets at 1 kHz (want: 0 % loss, max about 0.4 ms)
[ "$(id -u)" -eq 0 ] || { echo "Run as root: sudo ./tune_realtime.sh"; exit 1; }
SAVE=/var/backups/rcmdraw-realtime/session-before
GOVS=/sys/devices/system/cpu/cpu*/cpufreq/scaling_governor

if [ "$1" = "--undo" ]; then
    [ -d "$SAVE" ] || { echo "Nothing saved ($SAVE)"; exit 1; }
    while read -r g v; do echo "$v" > "$g" 2>/dev/null; done < "$SAVE/governors"
    cpupower idle-set -E > /dev/null && echo "CPU sleep states: on again"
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

# ---------------------------------------------------------------- tune
echo performance | tee $GOVS > /dev/null
cpupower idle-set -D 0 > /dev/null && echo "CPU sleep states: off" || echo "WARNING: cpupower idle-set failed"
if [ -n "$NIC" ]; then
    ethtool -C "$NIC" rx-usecs 0 2>/dev/null && echo "$NIC: rx-usecs 0" || echo "$NIC: rx-usecs not settable"
    ethtool --set-eee "$NIC" eee off 2>/dev/null && echo "$NIC: EEE off" || echo "$NIC: EEE not settable"
else
    echo "WARNING: no network route to the robot at $ROBOT (cable? IP?): network card not tuned"
fi
if [ -n "$APP_PID" ]; then
    prlimit --pid "$APP_PID" --memlock=unlimited:unlimited --rtprio=99:99 \
        && echo "App (pid $APP_PID): memlock unlimited, rtprio 99" || echo "WARNING: prlimit on pid $APP_PID failed"
fi
echo "Governor: $(sort -u $GOVS | paste -sd, -)  (want: performance)"

if [ -n "$NIC" ]; then
    sleep 3                                    # the link may have dropped (ethtool)
    echo "Robot ping on $NIC (want: 0% loss, max about 0.4 ms):"
    ping "$ROBOT" -i 0.001 -c 1000 -s 1200 -q | tail -2
fi
