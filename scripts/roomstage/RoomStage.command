#!/bin/zsh
set -eu
cd "${0:A:h}/../.."
export PATH="$PWD/.venv-gpu/bin:$PWD/.venv/bin:$PATH:/opt/homebrew/bin"
port=${ROOMSTAGE_PORT:-7860}
url="http://127.0.0.1:$port"
studio_ready() {
    curl -fsS --max-time 2 --noproxy '*' "$url/api/health" 2>/dev/null | grep -q '"app": "RoomStage"'
}

if ! studio_ready; then
    if ! python3 -c 'from PIL import Image, ImageOps' >/dev/null 2>&1; then
        echo "Для запуска нужен Python с Pillow. Инструкция в README.md."
        exit 1
    fi
    if [[ "${1:-}" != --no-open ]]; then
        (
            for attempt in {1..50}; do
                if studio_ready; then
                    open "$url"
                    break
                fi
                sleep 0.2
            done
        ) &
    fi
    echo "RoomStage откроется по адресу $url. Для остановки нажмите Ctrl+C."
    exec python3 scripts/roomstage/server.py --port "$port"
fi
if [[ "${1:-}" != --no-open ]]; then
    open "$url"
fi
