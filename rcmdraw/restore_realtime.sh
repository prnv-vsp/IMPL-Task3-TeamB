#!/usr/bin/env bash
# Puts back what setup_realtime.sh saved before it changed the PC (limits, GRUB kernel parameters, irqbalance,
# CPU governor service, the realtime group). Then reboot.
#   sudo ./restore_realtime.sh                                       # the latest backup
#   sudo ./restore_realtime.sh /var/backups/rcmdraw-realtime/<time>  # a given one
set -e
[ "$(id -u)" -eq 0 ] || { echo "Run with sudo: sudo ./restore_realtime.sh"; exit 1; }
BACKUP="${1:-$(ls -d /var/backups/rcmdraw-realtime/*/ 2>/dev/null | sort | tail -1)}"
BACKUP="${BACKUP%/}"
[ -d "$BACKUP" ] || { echo "No backup found (/var/backups/rcmdraw-realtime/)"; exit 1; }
echo "Restoring $BACKUP"
cat "$BACKUP/info.txt"
for f in /etc/security/limits.conf /etc/default/grub /etc/default/irqbalance \
         /etc/systemd/system/cpu-performance.service; do
    saved="$BACKUP/$(echo "$f" | tr / _)"
    if [ -f "$saved" ]; then
        cp -p "$saved" "$f"; echo "  $f: restored"
    elif grep -qx "$f" "$BACKUP/absent" 2>/dev/null && [ -f "$f" ]; then
        if [ "$f" = /etc/systemd/system/cpu-performance.service ]; then
            systemctl disable --now cpu-performance.service >/dev/null 2>&1 || true
        fi
        rm -f "$f"; echo "  $f: removed (it was not there before)"
    fi
done
systemctl daemon-reload
if [ "$(cat "$BACKUP/service_enabled" 2>/dev/null)" != "enabled" ]; then
    systemctl disable cpu-performance.service >/dev/null 2>&1 || true
fi
update-grub >/dev/null 2>&1 || grub-mkconfig -o /boot/grub/grub.cfg >/dev/null || true
echo "  GRUB: regenerated (kernel parameters as before after the reboot)"
systemctl restart irqbalance 2>/dev/null || true
if [ -f "$BACKUP/governors" ]; then
    while read -r g v; do echo "$v" > "$g" 2>/dev/null || true; done < "$BACKUP/governors"
    echo "  CPU governors: as before ($(cut -d' ' -f2 "$BACKUP/governors" | sort -u | paste -sd, -))"
fi
USER_NAME="$(cat "$BACKUP/user")"
if [ "$(cat "$BACKUP/user_in_group")" = no ]; then
    gpasswd -d "$USER_NAME" realtime >/dev/null 2>&1 || true; echo "  $USER_NAME: out of the realtime group"
fi
if [ "$(cat "$BACKUP/group_existed")" = no ]; then
    groupdel realtime 2>/dev/null || true; echo "  group realtime: removed"
fi
echo "Done. REBOOT now."
