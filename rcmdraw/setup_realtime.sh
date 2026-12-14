#!/usr/bin/env bash
# One-time setup on the robot PC, in one go:
#   - real-time permissions (Franka's docs): rtprio 99, memlock unlimited (group realtime)
#   - CPU governor 'performance' on every core, now and after every reboot
#   - a core of its own for the robot process: no other processes (isolcpus), no timer ticks (nohz_full),
#     no RCU callbacks (rcu_nocbs), no device interrupts (irqaffinity, irqbalance)
# First it saves what the PC has now; restore_realtime.sh puts that back.
#   sudo ./setup_realtime.sh        # robot core 2 (rcmdraw/robot/system.py: DEFAULT_CORE / RCMDRAW_CPU)
#   sudo ./setup_realtime.sh 3      # another core
# Then REBOOT. Check: ulimit -r -> 99, ulimit -l -> unlimited, cat /sys/devices/system/cpu/isolated -> 2;
# the robot log's "robot process:" line shows it too.
set -e
[ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo ./setup_realtime.sh"; exit 1; }
USER_NAME="${SUDO_USER:-$USER}"
CORE="${1:-2}"
LAST=$(( $(nproc --all) - 1 ))
[ "$CORE" -ge 0 ] && [ "$CORE" -le "$LAST" ] || { echo "No core $CORE (cores 0-$LAST)"; exit 1; }

# ---------------------------------------------------------------- 1. save what the PC has now
BACKUP=/var/backups/rcmdraw-realtime/$(date +%Y%m%d-%H%M%S)
mkdir -p "$BACKUP"
for f in /etc/security/limits.conf /etc/default/grub /etc/default/irqbalance \
         /etc/systemd/system/cpu-performance.service; do
    [ -f "$f" ] && cp -p "$f" "$BACKUP/$(echo "$f" | tr / _)" || echo "$f" >> "$BACKUP/absent"
done
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    [ -f "$g" ] && echo "$g $(cat "$g")" >> "$BACKUP/governors"
done
getent group realtime >/dev/null && echo yes > "$BACKUP/group_existed" || echo no > "$BACKUP/group_existed"
id -nG "$USER_NAME" | tr ' ' '\n' | grep -qx realtime && echo yes > "$BACKUP/user_in_group" \
    || echo no > "$BACKUP/user_in_group"
echo "$USER_NAME" > "$BACKUP/user"
systemctl is-enabled cpu-performance.service > "$BACKUP/service_enabled" 2>/dev/null || true
{   echo "date: $(date)"; echo "kernel: $(uname -a)"; echo "cmdline: $(cat /proc/cmdline)"
    echo "isolated: $(cat /sys/devices/system/cpu/isolated 2>/dev/null)"
    echo "limits of $USER_NAME: $(su - "$USER_NAME" -c 'echo rtprio $(ulimit -r), memlock $(ulimit -l)' 2>/dev/null)"
} > "$BACKUP/info.txt"
echo "Saved the current settings: $BACKUP  (undo: sudo ./restore_realtime.sh)"

# ---------------------------------------------------------------- 2. real-time permissions
groupadd -f realtime
usermod -aG realtime "$USER_NAME"
LIMITS=/etc/security/limits.conf
grep -q '^@realtime - rtprio' "$LIMITS" || echo '@realtime - rtprio 99' >> "$LIMITS"
grep -q '^@realtime - memlock' "$LIMITS" || echo '@realtime - memlock unlimited' >> "$LIMITS"
echo "Real-time permissions: group realtime (rtprio 99, memlock unlimited), $USER_NAME in it"

# ---------------------------------------------------------------- 3. CPU governor 'performance'
# Yash's bring-up: with powersave the 1 kHz loop broke off (communication_constraints_violation).
cat > /etc/systemd/system/cpu-performance.service <<'UNIT'
[Unit]
Description=CPU governor performance (Franka FR3 1 kHz control loop)
After=multi-user.target

[Service]
Type=oneshot
ExecStart=/bin/sh -c 'for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do echo performance > "$g"; done'
RemainAfterExit=yes

[Install]
WantedBy=multi-user.target
UNIT
systemctl daemon-reload
systemctl enable --now cpu-performance.service >/dev/null 2>&1 \
    && echo "CPU governor: performance (now and after reboots)" \
    || echo "WARNING: could not set the CPU governor (no cpufreq?)"

# ---------------------------------------------------------------- 4. a core of its own (after the reboot)
OTHERS=$(seq 0 "$LAST" | grep -vx "$CORE" | paste -sd, -)
PARAMS="isolcpus=$CORE nohz_full=$CORE rcu_nocbs=$CORE irqaffinity=$OTHERS"
GRUB=/etc/default/grub
if [ ! -f "$GRUB" ]; then
    echo "WARNING: no $GRUB: core $CORE not isolated (kernel parameters: $PARAMS)"
elif grep -q "isolcpus=" "$GRUB"; then
    echo "Core isolation: already in $GRUB, not changed: $(grep -o 'isolcpus=[^ \"]*' "$GRUB")"
else
    sed -i "s/^GRUB_CMDLINE_LINUX_DEFAULT=\"\(.*\)\"/GRUB_CMDLINE_LINUX_DEFAULT=\"\1 $PARAMS\"/" "$GRUB"
    grep -q "isolcpus=$CORE" "$GRUB" || { echo "WARNING: no GRUB_CMDLINE_LINUX_DEFAULT line in $GRUB"; }
    update-grub >/dev/null 2>&1 || grub-mkconfig -o /boot/grub/grub.cfg >/dev/null
    echo "Core isolation: $PARAMS (active after the reboot)"
fi
if [ -f /etc/default/irqbalance ]; then
    grep -q '^IRQBALANCE_BANNED_CPULIST=' /etc/default/irqbalance \
        || echo "IRQBALANCE_BANNED_CPULIST=$CORE" >> /etc/default/irqbalance
    systemctl restart irqbalance 2>/dev/null || true
    echo "irqbalance: no interrupts on core $CORE"
fi

uname -v | grep -q PREEMPT_RT && echo "Kernel: PREEMPT_RT ok." || echo "WARNING: this kernel is not PREEMPT_RT (uname -v)."
echo
echo "Done. REBOOT now, then check: ulimit -r (99), ulimit -l (unlimited), cat /sys/devices/system/cpu/isolated ($CORE)."
echo "Undo: sudo ./restore_realtime.sh   (puts back $BACKUP)"
