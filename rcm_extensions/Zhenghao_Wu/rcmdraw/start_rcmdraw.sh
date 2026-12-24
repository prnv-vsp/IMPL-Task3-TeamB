#!/usr/bin/env bash
# Start the rcmdraw UI (Streamlit, local only: no account needed) in the background and open it in the browser.
# ALWAYS starts the code of THIS folder: a server already running (old code, another checkout, started by hand) is
# stopped first. Prints the branch and commit it starts (also shown in the UI sidebar and in every robot job log).
# First start: creates .venv and installs requirements. Log: logs/streamlit.log. Stop: ./stop_rcmdraw.sh
cd "$(dirname "$(readlink -f "$0")")" || exit 1
PORT="${RCMDRAW_PORT:-8501}"
URL="http://localhost:$PORT"
LOG=logs/streamlit.log
mkdir -p logs

fail() {
    echo "$1" >&2
    notify-send "rcmdraw" "$1" 2>/dev/null || true
    exit 1
}
up() { (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; }      # no curl needed

CODE="$(git rev-parse --abbrev-ref HEAD 2>/dev/null) $(git log -1 --format='%h %cd %s' --date=format:'%Y-%m-%d %H:%M' 2>/dev/null)"
echo "Code: $(pwd)"
echo "      $CODE"
if up; then
    echo "Stopping the rcmdraw that runs now (it may be older code)..."
    PORT="$PORT" ./stop_rcmdraw.sh >/dev/null
    up && fail "Port $PORT is still taken after stopping: close the other program (fuser -v $PORT/tcp shows it)."
fi
if [ ! -x .venv/bin/streamlit ]; then
    echo "First start: creating .venv and installing requirements (a few minutes)..."
    notify-send "rcmdraw" "First start: installing, this takes a few minutes..." 2>/dev/null || true
    python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' \
        || fail "Python 3.10 or newer is needed (python3 --version)."
    rm -rf .venv
    python3 -m venv .venv >>"$LOG" 2>&1 \
        || fail "Could not create .venv: install it with  sudo apt install python3-venv  (see rcmdraw/$LOG)"
    .venv/bin/pip install -q --upgrade pip >>"$LOG" 2>&1
    .venv/bin/pip install -r requirements.txt >>"$LOG" 2>&1 \
        || { tail -15 "$LOG" >&2; fail "Installing the UI requirements failed (last lines of rcmdraw/$LOG above)"; }
fi
# optional packages (camera, sim, robot): every start installs the ones that are missing, also in an older .venv
missing=""
for pkg in $(grep -v '^\s*#' requirements-robot.txt | grep -v '^\s*$'); do
    module="${pkg%%[=<>]*}"
    .venv/bin/python -c "import $module" 2>/dev/null && continue
    echo "  installing optional: $pkg"
    .venv/bin/pip install "$pkg" >>"$LOG" 2>&1 || missing="$missing $pkg"
done
if [ -n "$missing" ]; then
    echo "WARNING: not installed:$missing (see rcmdraw/$LOG). The app starts without them:" >&2
    echo "  pyrealsense2 = real camera, mujoco = simulation, pylibfranka = real robot." >&2
fi
others=$(pgrep -af "streamlit run" | grep -v -- "--server.port $PORT")
if [ -n "$others" ]; then          # e.g. EraseBot or a hand-started rcmdraw: one of them may hold the D435
    echo "WARNING: other Streamlit apps run (only one program can open the D435):" >&2
    echo "$others" | sed 's/^/  /' >&2
    echo "  Stop them with: pkill -f 'streamlit run'   (then ./start_rcmdraw.sh again)" >&2
fi
echo "=== $(date) start on port $PORT, code: $CODE" >>"$LOG"
nohup setsid .venv/bin/streamlit run app/streamlit_app.py --server.port "$PORT" --server.headless true \
    >>"$LOG" 2>&1 < /dev/null &
for _ in $(seq 90); do
    sleep 0.5
    if up; then
        xdg-open "$URL" >/dev/null 2>&1 &
        echo "rcmdraw runs on $URL (stop it with ./stop_rcmdraw.sh)"
        exit 0
    fi
done
tail -15 "$LOG" >&2
fail "rcmdraw did not start (last lines of rcmdraw/$LOG above)"
