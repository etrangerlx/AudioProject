#!/bin/bash
# 在用户自己的终端运行: 推送 SpeexDSP 测试程序到真机并执行
# 前提: adb 在用户终端可正常识别设备 (USB 调试已开启)
# 用法: bash scripts/run_speexdsp_test_on_device.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ADB="$ROOT/android-sdk/platform-tools/adb"
TEST_BIN="$ROOT/.build/speexdsp_test/speexdsp_test"
SP_LIB="$ROOT/.build/speexdsp-android/arm64-v8a/shared/libspeexdsp.so"

[ -f "$TEST_BIN" ] || { echo "缺少 $TEST_BIN, 请先编译"; exit 1; }
[ -f "$SP_LIB" ] || { echo "缺少 $SP_LIB, 请先运行 scripts/build_speexdsp_android.sh"; exit 1; }

# 重启 adb server, 确保由当前用户终端环境接管 (agent 沙箱启动的 server 无 USB 写权限)
"$ADB" kill-server 2>/dev/null || true
"$ADB" start-server
"$ADB" devices

"$ADB" push "$TEST_BIN" /data/local/tmp/speexdsp_test
"$ADB" push "$SP_LIB" /data/local/tmp/libspeexdsp.so
"$ADB" shell "chmod 755 /data/local/tmp/speexdsp_test"
echo "===== 真机运行结果 ====="
"$ADB" shell "cd /data/local/tmp && LD_LIBRARY_PATH=. ./speexdsp_test"