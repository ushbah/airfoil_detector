#!/bin/bash
# Serve the web demo to other devices on the same network: ./serve.sh [port]
set -e
cd "$(dirname "$0")"
PORT="${1:-8501}"
PY="../env/bin/python"
[ -x "$PY" ] || PY="python3"

if lsof -nP -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "Port $PORT is already in use. Try: ./serve.sh $((PORT + 1))" >&2
    exit 1
fi

IFACE="$(route -n get default 2>/dev/null | awk '/interface:/{print $2}')"
IP="$(ipconfig getifaddr "${IFACE:-en0}" 2>/dev/null || true)"
echo "This computer:  http://localhost:$PORT"
echo "Other devices:  http://${IP:-IP-of-this-computer}:$PORT"
echo "Press Ctrl+C to stop."

# caffeinate stops the Mac idling to sleep while the app is being served
exec caffeinate -i "$PY" -m streamlit run app.py --server.address 0.0.0.0 --server.port "$PORT"
