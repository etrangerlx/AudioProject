#!/bin/bash
# 环境自检：SDK/NDK/adb/Python 参考
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SDK="$ROOT/android-sdk"
ok=0; fail=0
check() {  # check <描述> <命令>
    if eval "$2" >/dev/null 2>&1; then echo "  OK  $1"; ok=$((ok+1));
    else echo "  FAIL $1"; fail=$((fail+1)); fi
}
echo "== Android SDK ($SDK) =="
check "platforms;android-33"   "test -f $SDK/platforms/android-33/android.jar"
check "build-tools;33.0.2"     "test -x $SDK/build-tools/33.0.2/aapt2"
check "cmake;3.22.1"           "test -x $SDK/cmake/3.22.1/bin/cmake"
check "ndk;25.1.8937393"       "test -f $SDK/ndk/25.1.8937393/source.properties"
check "adb"                    "adb version"
echo "== 构建工具 =="
check "gradle 7.5"             "$ROOT/.tools/gradle-7.5/bin/gradle --version"
check "cmake >= 3.14"          "cmake --version"
echo "== Python 参考环境 (conda env_MNN) =="
PY=/home/leixian/workspaces/software/miniconda3/envs/env_MNN/bin/python
check "numpy"                  "$PY -c 'import numpy'"
check "torch"                  "$PY -c 'import torch'"
check "onnxruntime"            "$PY -c 'import onnxruntime'"
check "torchaudio(/tmp/pylibs)" "PYTHONPATH=/tmp/pylibs $PY -c 'import torchaudio'"
check "MNNConvert"             "/home/leixian/workspaces/projects/AIInfer/MNN/build/MNNConvert -v"
echo "== 模型产物 =="
check "models/asr_ctc.mnn"     "test -f $ROOT/models/asr_ctc.mnn"
check "models/vocab.txt"       "test -f $ROOT/models/vocab.txt"
check "assets 打包"            "test -f $ROOT/app/app/src/main/assets/asr_ctc.mnn"
echo "== 设备 =="
check "adb 设备已连接"         "adb get-state"
echo "总结: OK=$ok FAIL=$fail"
[ "$fail" -eq 0 ] && echo "ENV_CHECK_PASS" || echo "ENV_CHECK_FAIL"
