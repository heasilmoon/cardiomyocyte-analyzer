#!/bin/bash
# Cardiomyocyte Analyzer — one-click start for macOS (double-click this file).
# First run: creates a Python virtual environment and installs dependencies.
# Every run: pulls the latest code (if this is a git checkout), then starts
# the server and opens http://localhost:8000 in the browser.
# Stop the server with Ctrl+C in this window (or just close the window).
set -e
cd "$(dirname "$0")"

if command -v git >/dev/null 2>&1 && [ -d .git ]; then
  echo "[1/4] 최신 코드 받는 중 (git pull)..."
  git pull --ff-only || echo "  (git pull 실패 — 인터넷 연결이나 로컬 변경을 확인하세요. 기존 코드로 계속합니다.)"
fi

cd backend
# Pick the newest Python 3.11+ we can find. macOS ships an old python3 (3.9)
# with the Xcode command line tools that comes first on PATH, so prefer the
# python.org framework install, then versioned commands, then plain python3.
PY=""
for cand in /Library/Frameworks/Python.framework/Versions/3.1[1-9]/bin/python3 \
            python3.13 python3.12 python3.11 python3; do
  if command -v "$cand" >/dev/null 2>&1 && "$cand" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
    PY=$(command -v "$cand"); break
  fi
done
# The loop above visits versioned framework paths oldest-first; take the newest.
newest=$(ls -d /Library/Frameworks/Python.framework/Versions/3.1[1-9]/bin/python3 2>/dev/null | tail -1)
if [ -n "$newest" ]; then PY="$newest"; fi
if [ -z "$PY" ]; then
  echo "Python 3.11 이상이 없습니다 (지금 python3: $(python3 --version 2>&1))."
  echo "https://www.python.org/downloads/ 에서 설치한 뒤 이 파일을 다시 실행하세요."
  read -r -p "Enter를 누르면 닫힙니다." _
  exit 1
fi
echo "사용할 Python: $PY ($("$PY" --version))"

# A half-made .venv (interrupted first run, or made before Python was
# installed) has no pip; rebuild it instead of failing with "pip not found".
if [ ! -x .venv/bin/python ] || ! .venv/bin/python -m pip --version >/dev/null 2>&1 \
   || ! .venv/bin/python -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' 2>/dev/null; then
  echo "[2/4] 가상환경 만드는 중 (최초 1회)..."
  rm -rf .venv
  $PY -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate

echo "[3/4] 필요한 패키지 확인/설치 중..."
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt

echo "[4/4] 서버 시작: http://localhost:8000  (끝내려면 이 창에서 Ctrl+C)"
( sleep 3; open "http://localhost:8000" ) &
exec python -m uvicorn app.main:app --host 127.0.0.1 --port 8000
