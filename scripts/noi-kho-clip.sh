#!/usr/bin/env bash
# Noi kho clip co san vao AI Video Studio tren macOS.
# Su dung: bash scripts/noi-kho-clip.sh --kho-clip <thu_muc> [--thu-kho] [--khong-phan-tich] [--gioi N]
set -euo pipefail

KHO_CLIP=""
THU_KHO=0
KHONG_PHAN_TICH=0
GIOI=0

while [ $# -gt 0 ]; do
  case "$1" in
    --kho-clip) KHO_CLIP="$2"; shift 2 ;;
    --kho-clip=*) KHO_CLIP="${1#--kho-clip=}"; shift ;;
    --thu-kho) THU_KHO=1; shift ;;
    --khong-phan-tich) KHONG_PHAN_TICH=1; shift ;;
    --gioi) GIOI="$2"; shift 2 ;;
    *) echo "Tuy chon khong hop le: $1" >&2; exit 2 ;;
  esac
done

if [ -z "$KHO_CLIP" ] || [ ! -d "$KHO_CLIP" ]; then
  echo "Can --kho-clip <thu_muc_ton_tai>." >&2
  exit 2
fi

export PYTHONUTF8=1
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GOC="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$GOC"

ARGS=("run" "python" "-m" "vian_studio.tools.connect_clips" "--folder" "$KHO_CLIP")
[ "$THU_KHO" -eq 1 ] && ARGS+=("--dry-run")
[ "$KHONG_PHAN_TICH" -eq 1 ] && ARGS+=("--no-analyze")
[ "$GIOI" -gt 0 ] && ARGS+=("--limit" "$GIOI")

exec uv "${ARGS[@]}"
