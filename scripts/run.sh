#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

echo "==> [1/4] Compiling Vulkan GLSL shaders -> SPIR-V..."
python3 tools/compile_shaders.py

CUDA_FLAG="OFF"
if command -v nvcc >/dev/null 2>&1; then
  CUDA_FLAG="ON"
fi

echo "==> [2/4] Configuring & building C++20 engine (CUDA=${CUDA_FLAG})..."
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DDESKCAM_ENABLE_SIMD=ON \
  -DDESKCAM_ENABLE_CUDA="${CUDA_FLAG}" \
  -DDESKCAM_ENABLE_VULKAN=ON \
  -DDESKCAM_BUILD_TESTS=ON \
  -DDESKCAM_BUILD_BENCHMARKS=ON \
  -DDESKCAM_BUILD_PYTHON=ON
cmake --build build --parallel

if [ ! -d "ui/dist" ] || [ "${1:-}" = "--rebuild-ui" ]; then
  echo "==> [3/4] Building vecframe Studio UI..."
  (cd ui && npm install && npm run build)
else
  echo "==> [3/4] Using existing ui/dist bundle (pass --rebuild-ui to rebuild)"
fi

echo "==> [4/4] Starting vecframe Studio at http://localhost:8000"
PYTHONPATH=build:. exec python3 -m uvicorn server.app:app --host 0.0.0.0 --port 8000
