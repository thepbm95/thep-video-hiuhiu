#!/usr/bin/env bash
# Cai dat thep-video-hiuhiu (AI Video Studio) tren macOS bang 1 lenh.
# Doi xung voi scripts/cai-dat.ps1 tren Windows.
#
# Tuy chon:
#   --thu-kho              Chay kho: chi kiem tra va in se lam gi, khong cai/ghi gi.
#   --dong-y               Tu dong dong y cai phan mem he thong (khong hoi lai).
#   --kho-clip <thu_muc>   Duong dan thu muc clip co san de noi kho.
#   --bo-qua-kho-clip      Khong hoi va khong noi kho clip.
#   --khong-ml             Bo qua goi ML (torch, whisper, easyocr, open_clip: vai GB).
#   --bo-qua-cai-phan-mem  Khong cai Homebrew/Python/uv/Node/pnpm/FFmpeg; dung cong cu san co.
#   -h, --help             Hien tro giup.

set -euo pipefail

THU_KHO=0
DONG_Y=0
KHO_CLIP=""
BO_QUA_KHO_CLIP=0
KHONG_ML=0
BO_QUA_CAI_PHAN_MEM=0

usage() {
  cat <<'EOF'
Su dung: bash scripts/cai-dat.sh [TUY CHON]

Tuy chon:
  --thu-kho              Chi kiem tra va in ke hoach, khong cai, khong ghi gi
  --dong-y               Dong y moi cau hoi cai phan mem
  --kho-clip <thu muc>   Duong dan thu muc clip co san de nhap va phan tich
  --bo-qua-kho-clip      Bo qua buoc noi kho clip
  --khong-ml             Khong cai goi ML (faster-whisper, easyocr, open_clip, torch)
  --bo-qua-cai-phan-mem  Khong cai cong cu he thong
  -h, --help             Hien huong dan nay
EOF
}

while [ $# -gt 0 ]; do
  case "$1" in
    --thu-kho) THU_KHO=1; shift ;;
    --dong-y) DONG_Y=1; shift ;;
    --kho-clip)
      if [ $# -lt 2 ]; then
        echo "Loi: --kho-clip can 1 duong dan thu muc." >&2
        exit 2
      fi
      KHO_CLIP="$2"; shift 2 ;;
    --kho-clip=*) KHO_CLIP="${1#--kho-clip=}"; shift ;;
    --bo-qua-kho-clip) BO_QUA_KHO_CLIP=1; shift ;;
    --khong-ml) KHONG_ML=1; shift ;;
    --bo-qua-cai-phan-mem) BO_QUA_CAI_PHAN_MEM=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *)
      echo "Tuy chon khong hop le: $1" >&2
      usage >&2
      exit 2 ;;
  esac
done

export PYTHONUTF8=1
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
GOC="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$GOC"

if [ -t 1 ]; then
  C_RESET='\033[0m'; C_CYAN='\033[36m'; C_GREEN='\033[32m'
  C_YELLOW='\033[33m'; C_RED='\033[31m'
else
  C_RESET=''; C_CYAN=''; C_GREEN=''; C_YELLOW=''; C_RED=''
fi

say()  { printf '%b%s%b\n' "${2:-}" "$1" "$C_RESET"; }
step() { printf '\n%b=== %s ===%b\n' "$C_CYAN" "$1" "$C_RESET"; }

has_cmd() { command -v "$1" >/dev/null 2>&1; }

refresh_path() {
  if [ -x /opt/homebrew/bin/brew ]; then
    eval "$(/opt/homebrew/bin/brew shellenv)"
  elif [ -x /usr/local/bin/brew ]; then
    eval "$(/usr/local/bin/brew shellenv)"
  fi
  if [ -d "$HOME/.local/bin" ]; then
    case ":$PATH:" in
      *":$HOME/.local/bin:"*) ;;
      *) export PATH="$HOME/.local/bin:$PATH" ;;
    esac
  fi
  for pydir in /opt/homebrew/opt/python@3.12/libexec/bin /usr/local/opt/python@3.12/libexec/bin; do
    if [ -d "$pydir" ]; then
      case ":$PATH:" in
        *":$pydir:"*) ;;
        *) export PATH="$pydir:$PATH" ;;
      esac
    fi
  done
  for nodedir in /opt/homebrew/opt/node@22/bin /usr/local/opt/node@22/bin; do
    if [ -d "$nodedir" ]; then
      case ":$PATH:" in
        *":$nodedir:"*) ;;
        *) export PATH="$nodedir:$PATH" ;;
      esac
    fi
  done
}

ask_yes_no() {
  local question="$1"
  if [ "$THU_KHO" -eq 1 ]; then
    say "[CHAY KHO] se hoi: $question" "$C_YELLOW"
    return 1
  fi
  if [ "$DONG_Y" -eq 1 ]; then
    say "$question -> co (--dong-y)"
    return 0
  fi
  local ans=""
  printf '%s [c/k]: ' "$question"
  read -r ans || true
  ans="$(printf '%s' "$ans" | tr '[:upper:]' '[:lower:]')"
  case "$ans" in
    c|co|y|yes) return 0 ;;
    *) return 1 ;;
  esac
}

run_step() {
  local label="$1"
  shift
  if [ "$THU_KHO" -eq 1 ]; then
    say "[CHAY KHO] $label: $*" "$C_YELLOW"
    return 0
  fi
  say ">> $label: $*" "$C_YELLOW"
  "$@"
}

test_python312() {
  if has_cmd python3.12; then
    return 0
  fi
  if has_cmd python3; then
    case "$(python3 --version 2>&1)" in
      "Python 3.12."*) return 0 ;;
    esac
  fi
  return 1
}

test_node_lts() {
  if ! has_cmd node; then
    return 1
  fi
  local ver major
  ver="$(node --version 2>/dev/null || true)"
  major="${ver#v}"
  major="${major%%.*}"
  case "$major" in
    ''|*[!0-9]*) return 1 ;;
    *) [ "$major" -ge 20 ] ;;
  esac
}

ensure_homebrew() {
  refresh_path
  if has_cmd brew; then
    return 0
  fi
  if [ "$BO_QUA_CAI_PHAN_MEM" -eq 1 ]; then
    return 1
  fi
  say "Homebrew: CHUA CO (can de tu cai cong cu tren macOS)" "$C_YELLOW"
  if ask_yes_no "Chua co Homebrew. Cai Homebrew ngay (co the hoi mat khau macOS)?"; then
    run_step "cai Homebrew" /bin/bash -c \
      '$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)'
    refresh_path
    has_cmd brew
    return $?
  fi
  return 1
}

install_brew_pkg() {
  local name="$1"
  local formula="$2"
  if [ "$BO_QUA_CAI_PHAN_MEM" -eq 1 ]; then
    say "Thieu $name (da chon --bo-qua-cai-phan-mem, khong cai)." "$C_RED"
    return 0
  fi
  if ! ask_yes_no "Thieu $name. Cai ngay?"; then
    if [ "$THU_KHO" -eq 0 ]; then
      say "Can $name de tiep tuc. Cai thu cong roi chay lai." "$C_RED"
      exit 1
    fi
    return 0
  fi
  if ensure_homebrew; then
    run_step "cai $name qua Homebrew" brew install "$formula"
    refresh_path
  else
    say "Khong co Homebrew de cai $name. Cai thu cong roi chay lai." "$C_RED"
    if [ "$THU_KHO" -eq 0 ]; then exit 1; fi
  fi
}

# ---------------------------------------------------------------- 1. Cong cu he thong
step "1/6 Kiem tra cong cu (Homebrew, Python 3.12, uv, Node LTS, pnpm, FFmpeg)"
refresh_path

if [ "$(uname -s)" != "Darwin" ]; then
  say "Canh bao: script nay thiet ke cho macOS (Darwin); dang chay tren $(uname -s)." "$C_YELLOW"
fi
if [ "$THU_KHO" -eq 1 ]; then
  say "Che do CHAY KHO: khong cai, khong ghi gi." "$C_YELLOW"
fi

MISSING=0

if has_cmd brew; then
  say "Homebrew: co ($(brew --version | head -n 1))" "$C_GREEN"
else
  say "Homebrew: chua co (chi can neu thieu cong cu ben duoi)" "$C_YELLOW"
fi

if has_cmd uv; then
  say "uv: co ($(uv --version))" "$C_GREEN"
else
  say "uv: THIEU" "$C_RED"; MISSING=$((MISSING + 1))
  if [ "$BO_QUA_CAI_PHAN_MEM" -eq 1 ]; then
    say "Thieu uv (da chon --bo-qua-cai-phan-mem, khong cai)." "$C_RED"
  elif ask_yes_no "Thieu uv. Cai ngay?"; then
    if has_cmd brew; then
      run_step "cai uv qua Homebrew" brew install uv
    else
      run_step "cai uv" /bin/sh -c 'curl -LsSf https://astral.sh/uv/install.sh | sh'
    fi
    refresh_path
  elif [ "$THU_KHO" -eq 0 ]; then
    say "Can uv de tiep tuc." "$C_RED"; exit 1
  fi
fi

if test_python312; then
  say "Python 3.12: co" "$C_GREEN"
else
  say "Python 3.12: THIEU" "$C_RED"; MISSING=$((MISSING + 1))
  if has_cmd brew || [ "$BO_QUA_CAI_PHAN_MEM" -eq 0 ]; then
    if has_cmd uv && ! has_cmd brew; then
      if ask_yes_no "Thieu Python 3.12. Cai qua uv?"; then
        run_step "cai Python 3.12 qua uv" uv python install 3.12
      elif [ "$THU_KHO" -eq 0 ]; then
        exit 1
      fi
    else
      install_brew_pkg "Python 3.12" "python@3.12"
    fi
  fi
fi

if test_node_lts; then
  say "Node.js: co ($(node --version))" "$C_GREEN"
else
  say "Node.js LTS (>= 20): THIEU" "$C_RED"; MISSING=$((MISSING + 1))
  install_brew_pkg "Node.js LTS (22)" "node@22"
fi

if has_cmd pnpm; then
  say "pnpm: co ($(pnpm --version))" "$C_GREEN"
else
  say "pnpm: THIEU" "$C_RED"; MISSING=$((MISSING + 1))
  if has_cmd brew; then
    install_brew_pkg "pnpm" "pnpm"
  elif has_cmd npm; then
    if [ "$BO_QUA_CAI_PHAN_MEM" -eq 0 ] && ask_yes_no "Thieu pnpm. Cai qua npm install -g pnpm?"; then
      run_step "cai pnpm" npm install -g pnpm
      refresh_path
    elif [ "$THU_KHO" -eq 0 ] && [ "$BO_QUA_CAI_PHAN_MEM" -eq 0 ]; then
      exit 1
    fi
  elif [ "$THU_KHO" -eq 1 ]; then
    say "[CHAY KHO] sau khi co Homebrew hoac Node.js: brew install pnpm (hoac npm install -g pnpm)" "$C_YELLOW"
  else
    say "Can Node.js hoac Homebrew truoc khi cai pnpm." "$C_RED"; exit 1
  fi
fi

if has_cmd ffmpeg && has_cmd ffprobe; then
  say "FFmpeg + ffprobe: co" "$C_GREEN"
else
  say "FFmpeg/ffprobe: THIEU" "$C_RED"; MISSING=$((MISSING + 1))
  install_brew_pkg "FFmpeg" "ffmpeg"
fi

if [ "$MISSING" -eq 0 ]; then
  say "Du cong cu. Khong can cai them." "$C_GREEN"
fi

if [ "$THU_KHO" -eq 0 ]; then
  for tool in uv node pnpm ffmpeg ffprobe; do
    if ! has_cmd "$tool"; then
      say "Van thieu $tool. Mo cua so Terminal MOI (de nhan PATH moi) roi chay lai bash scripts/cai-dat.sh." "$C_RED"
      exit 1
    fi
  done
fi

# ---------------------------------------------------------------- 2. Thu vien Python
step "2/6 Thu vien Python (uv sync)"
if [ "$KHONG_ML" -eq 1 ]; then
  say "Bo qua goi ML (--khong-ml)." "$C_YELLOW"
  run_step "cai thu vien Python" uv sync --inexact
else
  run_step "cai thu vien Python + ML" uv sync --inexact --extra ml
fi

# ---------------------------------------------------------------- 3. Giao dien web
step "3/6 Giao dien web (pnpm install + build)"
run_step "cai thu vien web" pnpm --dir apps/web install --frozen-lockfile
run_step "build giao dien" pnpm --dir apps/web build

# ---------------------------------------------------------------- 4. .env + CSDL
step "4/6 Cau hinh (.env) va co so du lieu moi (data/)"
if [ -f "$GOC/.env" ]; then
  say ".env da co: giu nguyen." "$C_GREEN"
elif [ "$THU_KHO" -eq 1 ]; then
  say "[CHAY KHO] se chep .env.example thanh .env" "$C_YELLOW"
else
  cp "$GOC/.env.example" "$GOC/.env"
  say "Da tao .env tu .env.example (studio chi mo tren may nay: 127.0.0.1)." "$C_GREEN"
fi
run_step "tao/cap nhat co so du lieu" uv run alembic -c apps/api/alembic.ini upgrade head

# ---------------------------------------------------------------- 5. Ho so du an
step "5/6 Ho so du an va danh muc san pham"
say "Studio khoi tao sach (khong du lieu thuong hieu co san)." "$C_GREEN"
say "Sau khi mo giao dien, vao Cai dat de nhap danh muc san pham (hoac dung mau trong samples/)."

# ---------------------------------------------------------------- 6. Noi kho clip
step "6/6 NOI KHO CLIP CO SAN (tuy chon)"
if [ "$BO_QUA_KHO_CLIP" -eq 1 ]; then
  say "Bo qua noi kho clip (--bo-qua-kho-clip). Co the tai clip truc tiep tren giao dien hoac chay noi kho sau." "$C_YELLOW"
else
  if [ -z "$KHO_CLIP" ]; then
    if [ "$THU_KHO" -eq 1 ]; then
      say "[CHAY KHO] se hoi duong dan thu muc clip co san (de trong = bo qua)." "$C_YELLOW"
    else
      say "Neu may nay da co thu muc chua clip nguon (mp4/mov), nhap duong dan de nhap + phan tich."
      say "Studio chi DOC clip, khong sua va khong xoa file goc. De trong = bo qua."
      printf 'Duong dan thu muc clip: '
      read -r KHO_CLIP || true
      KHO_CLIP="${KHO_CLIP#\"}"; KHO_CLIP="${KHO_CLIP%\"}"
      KHO_CLIP="${KHO_CLIP#\'}"; KHO_CLIP="${KHO_CLIP%\'}"
      case "$KHO_CLIP" in
        "~"|"~/"*) KHO_CLIP="$HOME${KHO_CLIP#\~}" ;;
      esac
    fi
  fi
  if [ -n "$KHO_CLIP" ]; then
    if [ ! -d "$KHO_CLIP" ]; then
      say "Khong thay thu muc: $KHO_CLIP (bo qua buoc noi kho; ban co the chay lai sau)." "$C_RED"
    else
      say "Nhap + phan tich clip co the mat lau tuy so clip va cau hinh may. In tien trinh moi 10 giay." "$C_YELLOW"
      if [ "$THU_KHO" -eq 1 ]; then
        run_step "noi kho clip" uv run python -m vian_studio.tools.connect_clips --folder "$KHO_CLIP" --dry-run
      else
        run_step "noi kho clip" uv run python -m vian_studio.tools.connect_clips --folder "$KHO_CLIP"
      fi
    fi
  fi
fi

printf '\n'
if [ "$THU_KHO" -eq 1 ]; then
  say "CHAY KHO XONG: chua cai/ghi gi. Bo --thu-kho de cai that." "$C_YELLOW"
else
  say "XONG. Khoi dong studio:  bash scripts/chay.sh" "$C_GREEN"
  say "Viet kich ban AI dung cong cu CLI da dang nhap goi dang ky (claude /login, codex, hoac agy), khong can API key." "$C_GREEN"
fi
exit 0
