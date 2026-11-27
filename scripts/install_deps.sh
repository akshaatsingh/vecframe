#!/usr/bin/env bash
set -euo pipefail

echo "==> Installing system dependencies for vecframe (deskcam-accel)..."

if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y --no-install-recommends \
    build-essential cmake ninja-build git glslang-tools \
    libvulkan1 mesa-vulkan-drivers \
    python3-dev python3-pip python3-venv python3-pybind11 pybind11-dev \
    nodejs npm
  echo "==> Installing Python packages from requirements.txt..."
  python3 -m pip install --break-system-packages -r requirements.txt 2>/dev/null \
    || python3 -m pip install -r requirements.txt
elif command -v brew >/dev/null 2>&1; then
  brew install cmake ninja glslang molten-vk pybind11 node python@3.12
  python3 -m pip install -r requirements.txt
else
  echo "Unsupported package manager. Install CMake >= 3.22, Ninja, C++20 compiler, glslangValidator, Node >= 20, and pip packages manually."
  exit 1
fi

echo "==> Dependencies installed! Run ./scripts/run.sh --rebuild-ui to build and launch vecframe Studio."
