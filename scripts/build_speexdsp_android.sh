#!/bin/bash
# 交叉编译 SpeexDSP 为 Android 库（默认 arm64-v8a，静态库 + 动态库）
# 源码缺失时自动 clone（github 直连失败则走代理）
# 用法: scripts/build_speexdsp_android.sh [ABI]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
NDK="$ROOT/android-sdk/ndk/25.1.8937393"
SRC="$ROOT/third_party/speexdsp"
ABI="${1:-arm64-v8a}"
PROXY="http://127.0.0.1:7897"

if [ ! -f "$SRC/CMakeLists.txt" ]; then
    mkdir -p "$(dirname "$SRC")"
    git clone --depth 1 https://github.com/xiph/speexdsp.git "$SRC" \
        || { echo "[speexdsp] 直连 clone 失败，尝试代理 $PROXY"; \
             https_proxy="$PROXY" http_proxy="$PROXY" \
                 git clone --depth 1 https://github.com/xiph/speexdsp.git "$SRC"; }
fi

build_one() {  # $1: shared|static
    local kind="$1" shared
    if [ "$kind" = shared ]; then shared=ON; else shared=OFF; fi
    local out="$ROOT/.build/speexdsp-android/$ABI/$kind"
    cmake -S "$SRC" -B "$out" \
        -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
        -DANDROID_ABI="$ABI" \
        -DANDROID_NATIVE_API_LEVEL=24 \
        -DCMAKE_BUILD_TYPE=Release \
        -DBUILD_SHARED_LIBS="$shared"
    cmake --build "$out" -j"$(nproc)"
    find "$out" -maxdepth 1 -name "libspeexdsp.*" -exec ls -la {} \;
}

build_one shared
build_one static

file "$ROOT/.build/speexdsp-android/$ABI/shared/libspeexdsp.so"
echo "[speexdsp-android] OK ($ABI)"