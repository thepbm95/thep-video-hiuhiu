#!/usr/bin/env bash
# Chay / khoi dong lai / dung AI Video Studio (API + worker) o nen tren macOS, mo trinh duyet.
# Doi xung voi scripts/chay.ps1 tren Windows.
#
# Tuy chon:
#   --port <so>             Cong HTTP (mac dinh 8000). Chi nghe tren 127.0.0.1.
#   --khoi-dong-lai         Dung ban dang chay (neu co) roi chay lai.
#   --dung                  Chi dung ban dang chay roi thoat.
#   --khong-mo-trinh-duyet  Khong tu mo trinh duyet.
#   --thu-kho               Chi in lenh, khong chay gi.
#   -h, --help              Hien tro giup.

set -euo pipefail

PORT=8000
KHOI_DONG_LAI=0
DUNG=0
KHONG_MO_TRINH_DUYET=0
THU_KHO=0

usage() {
  cat <<'EOF'
Su dung: bash scripts/chay.sh [TUY CHON]

Tuy chon:
  --port <so>             Cong HTTP (mac dinh: 8000)
  --khoi-dong-lai         Dung tien trinh dang chay roi khoi dong lai
  --dung                  Dung studio dang chay
  --khong-mo-trinh-duyet  Khong tu mo trinh duyet
  --thu-kho               Chi in lenh, khong thuc thi
  -h, --help              Hien huong dan nay
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --port)
      if [ $# -lt 2 ]; then echo "Loi: --port can so cong." >&2; exit 2; fi
      PORT="$2"; shift 2 ;;
    --port=*) PORT="${1#--port=}"; shift ;;
    --khoi-dong-lai) KHOI_DONG_LAI=1; shift ;;
    --dung) DUNG=1; shift ;;
    --khong-mo-trinh-duyet) KHONG_MO_TRINH_DUYET=1; shift ;;
    --thu-kho) THU_KHO=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Tuy chon khong hop le: $1" >&2; usage >&2; exit 2 ;;
  esac
done

case "$PORT" in
  ''|*[!0-9]*) echo "Cong khong hop le: $PORT" >&2; exit 2 ;;
esac

export PYTHONUTF8=1
if [ -x /opt/homebrew/bin/brew ]; then eval "$(/opt/homebrew/bin/brew shellenv)"; fi
if [ -x /usr/local/bin/brew ]; then eval "$(/usr/local/bin/brew shellenv)"; fi
[ -d "$HOME/.local/bin" ] && export PATH="$HOME/.local/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GOC="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$GOC"

URL="http://127.0.0.1:${PORT}"
PID_FILE="$GOC/data/chay.pids"
LOG_DIR="$GOC/data/logs"

test_health() {
  curl -fsS --max-time 3 "${URL}/api/health" >/dev/null 2>&1
}

open_browser() {
  [ "$KHONG_MO_TRINH_DUYET" -eq 1 ] && return 0
  if command -v open >/dev/null 2>&1; then
    open "$URL" >/dev/null 2>&1 || true
  fi
}

stop_running() {
  [ -f "$PID_FILE" ] || return 0
  while IFS= read -r pid || [ -n "$pid" ]; do
    case "$pid" in
      ''|*[!0-9]*) continue ;;
    esac
    if kill -0 "$pid" 2>/dev/null; then
      echo "Dung tien trinh $pid"
      if [ "$THU_KHO" -eq 0 ]; then
        kill "$pid" 2>/dev/null || true
        local w=0
        while [ "$w" -lt 5 ] && kill -0 "$pid" 2>/dev/null; do
          sleep 1
          w=$((w + 1))
        done
        if kill -0 "$pid" 2>/dev/null; then
          kill -9 "$pid" 2>/dev/null || true
        fi
      fi
    fi
  done < "$PID_FILE"
  if [ "$THU_KHO" -eq 0 ]; then
    rm -f "$PID_FILE"
  fi
}

if [ "$THU_KHO" -eq 1 ]; then
  echo "[CHAY KHO] uv run alembic -c apps/api/alembic.ini upgrade head"
  echo "[CHAY KHO] uv run uvicorn vian_studio.main:create_app --factory --host 127.0.0.1 --port ${PORT}"
  echo "[CHAY KHO] uv run python -m vian_studio.worker"
  stop_running
  exit 0
fi

if [ "$DUNG" -eq 1 ]; then
  stop_running
  echo "Da dung."
  exit 0
fi

if test_health && [ "$KHOI_DONG_LAI" -eq 0 ]; then
  echo "Studio dang chay: $URL"
  open_browser
  exit 0
fi

if [ "$KHOI_DONG_LAI" -eq 1 ]; then
  stop_running
fi

if ! command -v uv >/dev/null 2>&1; then
  echo "Chua co uv. Chay bash scripts/cai-dat.sh truoc." >&2
  exit 1
fi
if [ ! -d "$GOC/apps/web/out" ]; then
  echo "Chua build giao dien (apps/web/out). Chay bash scripts/cai-dat.sh truoc." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"

echo ">> Cap nhat co so du lieu..."
uv run alembic -c apps/api/alembic.ini upgrade head

STAMP="$(date +%Y%m%d-%H%M%S)"
nohup uv run uvicorn vian_studio.main:create_app --factory --host 127.0.0.1 --port "$PORT" \
  >"$LOG_DIR/api-${STAMP}.log" 2>"$LOG_DIR/api-${STAMP}.err.log" </dev/null &
API_PID=$!

nohup uv run python -m vian_studio.worker \
  >"$LOG_DIR/worker-${STAMP}.log" 2>"$LOG_DIR/worker-${STAMP}.err.log" </dev/null &
WORKER_PID=$!

printf '%s\n%s\n' "$API_PID" "$WORKER_PID" > "$PID_FILE"

echo ">> Cho studio len..."
READY=0
i=0
while [ "$i" -lt 60 ]; do
  sleep 1
  if ! kill -0 "$API_PID" 2>/dev/null; then
    break
  fi
  if test_health; then
    READY=1
    break
  fi
  i=$((i + 1))
done

if [ "$READY" -ne 1 ]; then
  echo "Studio khong len duoc. Xem nhat ky trong: $LOG_DIR" >&2
  stop_running
  exit 1
fi

echo "Studio dang chay: $URL  (dung: bash scripts/chay.sh --dung)"
open_browser
exit 0
