#!/bin/bash
# 交叉编译 MNN (arm64-v8a) 并把产物放入 app jniLibs
# 用法: scripts/build_mnn_android.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK_ROOT="$ROOT/android-sdk"
MNN_SRC="${MNN_SRC:-/home/leixian/workspaces/projects/AIInfer/MNN}"
NDK="$SDK_ROOT/ndk/25.1.8937393"
BUILD_DIR="$ROOT/.build/mnn-android"

export JAVA_HOME="$SDK_ROOT/jdk17"
export PATH="$JAVA_HOME/bin:$PATH"

mkdir -p "$BUILD_DIR" "$ROOT/app/app/src/main/jniLibs/arm64-v8a"
cd "$BUILD_DIR"
cmake "$MNN_SRC" \
    -DCMAKE_TOOLCHAIN_FILE="$NDK/build/cmake/android.toolchain.cmake" \
    -DCMAKE_BUILD_TYPE=Release \
    -DANDROID_ABI="arm64-v8a" \
    -DANDROID_STL="c++_shared" \
    -DANDROID_NATIVE_API_LEVEL=24 \
    -DMNN_BUILD_SHARED_LIBS=ON \
    -DMNN_ARM82=ON \
    -DMNN_OPENCL=OFF \
    -DMNN_BUILD_CONVERTER=OFF \
    -DMNN_BUILD_TOOLS=OFF \
    -DMNN_BUILD_DEMO=OFF \
    -DMNN_BUILD_TEST=OFF \
    -DMNN_BUILD_BENCHMARK=OFF \
    -DMNN_BUILD_OPENCV=OFF \
    -DMNN_IMGCODECS=OFF \
    -DMNN_BUILD_DIFFUSION=OFF \
    -DMNN_LOW_MEMORY=OFF \
    -DMNN_SUPPORT_TRANSFORMER_FUSE=ON \
    -DMNN_BUILD_FOR_ANDROID_COMMAND=true \
    -DMNN_USE_LOGCAT=false \
    -DCMAKE_CXX_FLAGS="-include cmath"
make -j"$(nproc)" MNN

cp -f "$BUILD_DIR/libMNN.so" "$ROOT/app/app/src/main/jniLibs/arm64-v8a/libMNN.so"
ls -la "$ROOT/app/app/src/main/jniLibs/arm64-v8a/"
echo "[mnn-android] OK"
