#!/bin/bash
# 在用户自己的终端运行: 安装 APK 到真机并验证 SpeexDSP 降噪链路工作
# 前提: agent 已完成 assembleDebug 构建
# 用法: bash scripts/verify_apk_on_device.sh
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ADB="$ROOT/android-sdk/platform-tools/adb"
APK="$ROOT/app/app/build/outputs/apk/debug/app-debug.apk"
PKG=com.audio.asr

[ -f "$APK" ] || { echo "缺少 $APK, 请先构建"; exit 1; }

"$ADB" kill-server 2>/dev/null || true
"$ADB" start-server
"$ADB" devices

"$ADB" install -r "$APK"
echo "===== 启动 App ====="
"$ADB" shell am start -n "$PKG/.MainActivity"
sleep 3
echo "===== 检查进程与崩溃 ====="
"$ADB" shell "pidof $PKG" && echo "进程存活" || echo "进程不存在(可能崩溃)"
"$ADB" logcat -d -t 200 | grep -iE "$PKG|asr_jni|speex|FATAL|AndroidRuntime" | tail -40 || true
echo "===== 验证完成: 请在手机上确认波形显示正常, 录音识别正常 ====="