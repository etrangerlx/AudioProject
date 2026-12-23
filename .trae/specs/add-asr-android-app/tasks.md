# Tasks

- [x] Task 1: 准备构建环境
  - [x] SubTask 1.1: 下载 Android 命令行工具并安装 `platforms;android-33`、`build-tools;33.0.2`、`cmake;3.22.1`、`ndk;25.1.8937393`（家目录不可写，改装到工程目录 `android-sdk/`，NDK 用官方 r25b zip 直链）
  - [x] SubTask 1.2: 建独立 Python 参考环境（conda `env_MNN` + torchaudio 经 `pip --target /tmp/pylibs`）
  - [x] SubTask 1.3: 编写 `scripts/env_check.sh` 验证工具链与 Python 参考环境

- [x] Task 2: 模型转换 ONNX → MNN
  - [x] SubTask 2.1: 编写 `scripts/convert_model.sh`，用 MNNConvert 生成 `models/asr_ctc.mnn`，复制 `vocab.txt`
  - [x] SubTask 2.2: 编写 `scripts/ref_onnx.py`：用 onnxruntime 对同一条 wav 的 fbank 输出 `log_probs` 并贪心解码出参考文本
  - [x] SubTask 2.3: 校验 MNN 与 ONNX 的 `log_probs` 最大绝对误差 ≤ 1e-3

- [x] Task 3: C++ 前端 fbank
  - [x] SubTask 3.1: 实现 `sdk/src/fbank.{h,cpp}`（预加重、去直流、Povey 窗、512 点 FFT、Kaldi mel 滤波器、log、`snip_edges=true`）
  - [x] SubTask 3.2: 实现语句级 CMVN（无偏 std，分母 n-1，下限 1e-5）
  - [x] SubTask 3.3: 提供特征 dump 入口，与 torchaudio 参考特征对比，误差 ≤ 1e-3

- [x] Task 4: C++ 推理与解码 SDK
  - [x] SubTask 4.1: 封装 MNN `Interpreter`（`createFromFile`/`createFromBuffer`、输入 `fbank`+`input_lengths`、输出 `log_probs`+`output_lengths`）
  - [x] SubTask 4.2: 实现词表加载与 CTC 贪心解码（blank_id=0，去重去 blank，UTF-8 拼接）
  - [x] SubTask 4.3: 暴露 `sdk/include/asr_sdk.h` 中的 C API（含重采样、错误码、文本释放）
  - [x] SubTask 4.4: 编写 `sdk/CMakeLists.txt` 与顶层 `CMakeLists.txt`，链接宿主 `libMNN.so`

- [x] Task 5: 宿主命令行工具与一致性验证
  - [x] SubTask 5.1: 实现 `tools/asr_cli.cpp`（支持 `--wav` 文件、`--pcm` 原始 PCM、`--dump-fbank`）
  - [x] SubTask 5.2: 在 ST-CMDS 上抽样 5 条以上 wav，对比 C++ SDK 与 Python(ONNX) 参考文本，要求字符错误率 0
  - [x] SubTask 5.3: 记录识别耗时（RTF）到验证输出

- [x] Task 6: 交叉编译 MNN（Android arm64-v8a）
  - [x] SubTask 6.1: 编写 `scripts/build_mnn_android.sh`（NDK 25 + CMake，`MNN_BUILD_SHARED_LIBS=ON`、`MNN_ARM82=ON`、`MNN_OPENCL=OFF`、`MNN_BUILD_CONVERTER=OFF`、API 24；MNN 源码缺 `<cmath>`，以 `-DCMAKE_CXX_FLAGS="-include cmath"` 注入，不改 MNN 源码）
  - [x] SubTask 6.2: 产出 `libMNN.so` 与 MNN 头文件，并放入 `app/app/src/main/jniLibs/arm64-v8a/`

- [x] Task 7: Android 工程骨架与 JNI
  - [x] SubTask 7.1: 创建 Gradle 工程（Gradle 7.5 / AGP 7.4.2 / compileSdk 33 / minSdk 24），`local.properties` 指向工程内 `android-sdk`
  - [x] SubTask 7.2: 编写 `app/src/main/cpp/CMakeLists.txt` 与 `jni_asr.cpp`，链接 SDK 与 `libMNN.so`，提供 `nativeCreate/nativeRecognize/nativeReadWavAsset/nativeDestroy` 与 assets 内存加载
  - [x] SubTask 7.3: 声明 `RECORD_AUDIO` 权限与基础主题/布局

- [x] Task 8: 录音与识别展示
  - [x] SubTask 8.1: 实现权限申请与 `AudioRecord` 16kHz 单声道录音（上限 30s）
  - [x] SubTask 8.2: 实现开始/停止按钮、状态行、结果 `TextView`、引擎加载结果提示
  - [x] SubTask 8.3: 加入 debug-only “识别示例音频”（`assets/test.wav`），复用同一条识别链路

- [x] Task 9: 端到端验证
  - [x] SubTask 9.1: Gradle 构建 APK，`adb install` 到设备 `1dcb4d68`，截图确认界面与“引擎就绪”
  - [x] SubTask 9.2: 真机点击“识别示例音频”，校对识别文本与参考文本一致
  - [x] SubTask 9.3: 交叉编译 `asr_cli`（arm64-v8a），`adb push` 到 `/data/local/tmp` 跑真机 wav 识别作为 SDK 侧证据
  - [x] SubTask 9.4: 更新 `.trae/specs/add-asr-android-app/checklist.md` 勾选结果

# Task Dependencies
- Task 2 依赖 Task 1
- Task 3、Task 4 依赖 Task 2（Task 3 与 Task 4 可并行）
- Task 6 依赖 Task 1（可与 Task 3/4 并行）
- Task 5 依赖 Task 3、Task 4
- Task 7 依赖 Task 4、Task 6
- Task 8 依赖 Task 7
- Task 9 依赖 Task 5、Task 8
