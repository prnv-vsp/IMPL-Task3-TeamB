#!/usr/bin/env bash
# Create RCMDraw.desktop (double-click launcher) for this checkout, here and in the app menu.
# The launcher needs the absolute path, so every teammate runs this once after cloning.
DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
write() {
    cat > "$1" <<DESKTOP
[Desktop Entry]
Type=Application
Name=RCM-Draw
Comment=Draw through the hole (RCM) with the Franka FR3
Exec="$DIR/start_rcmdraw.sh"
Icon=applications-graphics
Terminal=false
Categories=Development;
DESKTOP
    chmod +x "$1"
    gio set "$1" metadata::trusted true 2>/dev/null || true
}
write "$DIR/RCMDraw.desktop"
mkdir -p "$HOME/.local/share/applications"
write "$HOME/.local/share/applications/rcmdraw.desktop"
echo "Launcher created: $DIR/RCMDraw.desktop (double-click it) and 'RCM-Draw' in the app menu."
