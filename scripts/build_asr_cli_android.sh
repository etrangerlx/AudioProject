#!/bin/bash
# 交叉编译 asr_cli (arm64-v8a)，用于真机 /data/local/tmp 验证
# 用法: scripts/build_asr_cli_android.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK_ROOT="$ROOT/android-sdk"
NDK="$SDK_ROOT/ndk/25.1.8937393"
BUILD_DIR="$ROOT/.build/asr_cli-android"
MNN_LIB="$ROOT/app/app/src/main/jniLibs/arm64-v8a/libMNN.so"

mkdir -p "$BUILD_DIR"
cmake -S "$ROOT" -B "$BUILD_DIR" \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DANDROID_ABI="arm64-v8a" \
    -DANDROID_STL="c++_static" \
    -DANDROID_NATIVE_API_LEVEL=24 \
    -DMNN_ROOT="/home/leixian/workspaces/projects/AIInfer/MNN" \
    -DMNN_LIB="$MNN_LIB"
cmake --build "$BUILD_DIR" -j"$(nproc)" --target asr_cli
ls -la "$BUILD_DIR/asr_cli"
echo "[asr_cli-android] OK -> $BUILD_DIR/asr_cli"
