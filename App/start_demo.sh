#!/usr/bin/env bash
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BACKEND_DIR="$APP_DIR/backend"
FRONTEND_DIR="$APP_DIR/frontend"
VENV_PY="$BACKEND_DIR/.venv/bin/python"
VENV_UVICORN="$BACKEND_DIR/.venv/bin/uvicorn"

if [[ ! -x "$VENV_PY" ]]; then
  echo "[LỖI] Chưa tìm thấy $VENV_PY. Hãy tạo venv và cài requirements.txt trước."
  exit 1
fi

if [[ ! -d "$FRONTEND_DIR/node_modules" ]]; then
  echo "[LỖI] Chưa tìm thấy $FRONTEND_DIR/node_modules. Hãy chạy 'npm install' trong App/frontend."
  exit 1
fi

# Kiểm tra port bận trước khi chạy
for PORT in 7860 8000 5173; do
  if lsof -iTCP:"$PORT" -sTCP:LISTEN >/dev/null 2>&1; then
    echo "[CẢNH BÁO] Cổng $PORT đang được dùng bởi tiến trình khác:"
    lsof -nP -iTCP:"$PORT" -sTCP:LISTEN || true
    echo "Hãy dừng tiến trình cũ trước (hoặc chạy: kill -9 \$(lsof -t -iTCP:$PORT -sTCP:LISTEN))."
    exit 1
  fi
done

PIDS=()
cleanup() {
  echo ""
  echo "Đang dừng toàn bộ 3 dịch vụ Demo..."
  for pid in "${PIDS[@]:-}"; do
    if kill -0 "$pid" >/dev/null 2>&1; then
      kill "$pid" >/dev/null 2>&1 || true
    fi
  done
  wait >/dev/null 2>&1 || true
  echo "Đã tắt sạch Demo."
}
trap cleanup EXIT INT TERM

echo "========================================================"
echo "  CNN-GNN-HMER Demo Launcher (Checkpoint thật: M4/M3/M5)"
echo "========================================================"

echo "[1/3] Khởi chạy Model Server thật (127.0.0.1:7860)..."
(
  cd "$BACKEND_DIR"
  exec "$VENV_UVICORN" tools.real_m4_server:app --host 127.0.0.1 --port 7860
) &
PIDS+=($!)

for i in $(seq 1 45); do
  if curl -sf http://127.0.0.1:7860/health >/dev/null 2>&1; then
    echo "      -> Model Server sẵn sàng!"
    break
  fi
  if [[ "$i" -eq 45 ]]; then
    echo "[LỖI] Model Server không khởi động được sau 45 giây."
    exit 1
  fi
  sleep 1
done

echo "[2/3] Khởi chạy FastAPI Backend (127.0.0.1:8000)..."
(
  cd "$BACKEND_DIR"
  export M4_BACKEND=local_http
  export M4_API_URL=http://127.0.0.1:7860/recognize
  exec "$VENV_UVICORN" app.main:app --host 127.0.0.1 --port 8000
) &
PIDS+=($!)

for i in $(seq 1 20); do
  if curl -sf http://127.0.0.1:8000/api/health >/dev/null 2>&1; then
    echo "      -> Backend API sẵn sàng!"
    break
  fi
  sleep 0.5
done

echo "[3/3] Khởi chạy React Frontend (http://localhost:5173)..."
(
  cd "$FRONTEND_DIR"
  exec npm run dev -- --port 5173
) &
PIDS+=($!)

for i in $(seq 1 20); do
  if curl -sf http://127.0.0.1:5173 >/dev/null 2>&1; then
    echo "      -> Frontend sẵn sàng!"
    break
  fi
  sleep 0.5
done

echo ""
echo "  MO TRINH DUYET TAI: http://localhost:5173"
echo "  Nhan Ctrl+C trong cua so nay de tat sach ca 3 dich vu."
echo "========================================================"

wait
