# Audio_APP — Android 离线中文语音识别

基于 MNN 的端侧 ASR：将 Conformer-CTC ONNX 模型转换为 MNN 格式，封装 C++ 推理 SDK，并在 Android App 中实现麦克风录音与本地文字识别展示。

```
ONNX 模型 ──MNNConvert──> asr_ctc.mnn ──> C++ SDK (fbank + CMVN + MNN 推理 + CTC 解码)
                                              │
                        ┌─────────────────────┴──────────────────┐
                  宿主 asr_cli（wav → 文本）              Android App（录音 → 文字）
```

## 目录结构

```
Audio_APP/
├── CMakeLists.txt              # 宿主构建入口（ras_sdk 静态库 + asr_cli）
├── sdk/
│   ├── include/asr_sdk.h       # 对外 C API（宿主 CLI 与 Android JNI 共用）
│   └── src/                    # fbank 前端、MNN 推理、CTC 解码
├── tools/asr_cli.cpp           # 命令行识别工具
├── scripts/                    # 转换 / 构建 / 验证脚本
├── models/                     # asr_ctc.mnn、vocab.txt、deploy_config.json
├── third_party/                # 第三方源码（脚本自动 clone，不入库：speexdsp）
├── app/                        # Android 工程（Gradle 7.5 + AGP 7.4.2）
└── android-sdk/                # 工程内 SDK（platforms/build-tools/cmake/ndk/jdk17）
```

## 1. 环境配置

宿主机家目录不可写，所有工具链安装在**工程目录内**（`android-sdk/`、`.tools/`）。

### 1.1 Android SDK / NDK

| 组件 | 版本 | 位置 |
| --- | --- | --- |
| platform | android-33 | `android-sdk/platforms/android-33` |
| build-tools | 33.0.2 | `android-sdk/build-tools/33.0.2` |
| cmake | 3.22.1 | `android-sdk/cmake/3.22.1`（含 ninja，需 `cmake-data` 提供 Modules） |
| NDK | 25.1.8937393 (r25b) | `android-sdk/ndk/25.1.8937393` |
| JDK | 17.0.21 | `android-sdk/jdk17`（Gradle 运行用） |
| Gradle | 7.5 | `.tools/gradle-7.5` |

由于 `sdkmanager` 需要 JDK 17 且家目录不可写，实际采用**官方 zip 直链 + 解压**方式安装：

```bash
# platform / build-tools / cmake-data（示例）
curl -sSL -o /tmp/platform33.zip https://dl.google.com/android/repository/platform-33_r02.zip
curl -sSL -o /tmp/bt33.zip      https://dl.google.com/android/repository/build-tools_r33.0.2-linux.zip
curl -sSL -o /tmp/cmake-data.deb https://mirrors.aliyun.com/ubuntu/pool/main/c/cmake/cmake-data_3.22.1-1ubuntu1.22.04.2_all.deb
# NDK r25b
curl -sSL -o /tmp/ndk25.zip https://dl.google.com/android/repository/android-ndk-r25b-linux.zip
# cmake 二进制本体（Ubuntu deb）与 ninja（PyPI wheel）
```

解压布局：platform zip 顶层 `android-13/` 改名为 `platforms/android-33`；build-tools 同理改为 `33.0.2`；Ubuntu `cmake_3.22.1` deb 提供 `bin/cmake`，`cmake-data` deb 提供 `share/cmake-3.22`（缺它报 `Could not find CMAKE_ROOT`），ninja 从 `pip --target` 的 wheel 中拷贝到 `cmake/3.22.1/bin/`。

需写入 `android-sdk/licenses/android-sdk-license`（三个 hash），否则 AGP 拒绝构建：

```
24333f8a63b6825ea9c5514f83c2829b004d1fee
8933bad161af4178b1185d1a37fbf41ef5c9babb
d56f5187479451eabf01fb78af6dfcb131a6481e
```

### 1.2 Python 参考环境（验证用）

使用 conda 子环境 `env_MNN`（`/home/leixian/workspaces/software/miniconda3`），已含 numpy / torch(CPU) / onnxruntime；torchaudio 用 `--target` 补充，不污染环境：

```bash
PY=/home/leixian/workspaces/software/miniconda3/envs/env_MNN/bin/python
$PY -m pip install --target /tmp/pylibs torchaudio --no-deps \
    --index-url https://download.pytorch.org/whl/cpu
export PYTHONPATH=/tmp/pylibs   # 运行验证脚本时需要
```

### 1.3 MNN

- 宿主转换工具与预编译库：`/home/leixian/workspaces/projects/AIInfer/MNN/build`（`MNNConvert`、x86_64 `libMNN.so`）
- MNN 源码头文件：`/home/leixian/workspaces/projects/AIInfer/MNN/include`

### 1.4 环境自检

```bash
bash scripts/env_check.sh   # 期望: OK=16 FAIL=0, ENV_CHECK_PASS
```

## 2. 模型转换（ONNX → MNN）

```bash
bash scripts/convert_model.sh
# 默认输入 /home/leixian/workspaces/projects/PytorchProject/models/asr_ctc.onnx
# 输出 models/asr_ctc.mnn，并复制 vocab.txt / deploy_config.json 到 models/ 与 app assets
```

模型接口（已实测）：

| 项 | 值 |
| --- | --- |
| 输入 | `fbank` float32 `[1, T, 80]`；`input_lengths` int64 `[1]` |
| 输出 | `log_probs` float32 `[1, T/4, 4398]`；`output_lengths` int64 `[1]` |
| 词表 | 4398 行，首行 `<blk>`，blank_id = 0 |
| 下采样 | 两层 stride-2 卷积，输出帧数 = ceil(ceil(T/2)/2) |

数值校验（ONNX Runtime 为基准）：

```bash
export PYTHONPATH=/tmp/pylibs
WAV=/media/leixian/Ventoy/DataSets/asr_datasets/ST-CMDS-20170001_1-OS/20170001P00035A0006.wav
export LD_LIBRARY_PATH=/home/leixian/workspaces/projects/AIInfer/MNN/build
./build/asr_cli --model models/asr_ctc.mnn --vocab models/vocab.txt \
    --wav "$WAV" --dump-logits /tmp/mnn_logits.bin
$PY scripts/verify_logits.py --cpp /tmp/mnn_logits.bin --wav "$WAV"
# 期望: top10-candidate 区 max_abs_diff ≤ 1e-3（实测 9.35e-5），argmax 无失配
```

注：log_softmax 深尾部（log_prob < -30 的极小概率项）浮点实现差异可达 3e-3 量级，对解码无影响，不纳入校验。

## 3. C++ SDK 封装

### 3.1 前端（与训练侧严格对齐）

`sdk/src/fbank.cpp` 实现 Kaldi 风格 80 维 fbank：

- 采样率 16000，帧长 25ms（400 点）/ 帧移 10ms（160 点），`snip_edges=true`
- 去直流 → 预加重 0.97（Kaldi 语义：首样本同样处理）→ Povey 窗（0.85 次幂）
- 512 点 FFT（double 内部精度）→ 非归一化功率谱
- mel 滤波器：`low_freq=20`、`high_freq=0`(Nyquist)、线性 mel 域 `1127*ln(1+f/700)` 等距三角
- `log(max(energy, 1.19209e-07))`（float32 eps）
- 语句级 CMVN：`(x-mean)/max(σ,1e-5)`，σ 为**无偏**标准差（n-1），单帧跳过

校验（与 `torchaudio.compliance.kaldi.fbank` 同参数对比）：

```bash
./build/asr_cli ... --dump-fbank /tmp/cpp_fbank.bin
$PY scripts/verify_fbank.py --cpp /tmp/cpp_fbank.bin --wav "$WAV"
# 期望: max_abs_diff ≤ 1e-3（实测 7.7e-4），帧数一致
```

### 3.2 对外 C API

```c
typedef struct AsrEngine AsrEngine;

AsrEngine* asr_create(const char* mnnPath, const char* vocabPath, int numThreads);
AsrEngine* asr_create_from_buffer(const void* mnnBuf, size_t mnnSize,   // Android assets 用
                                  const char* vocabData, size_t vocabLen, int numThreads);
const char* asr_recognize_pcm16(AsrEngine* h, const short* pcm, int numSamples, int sampleRate);
void  asr_free_text(const char* text);
const char* asr_last_error(AsrEngine* h);
int   asr_debug_fbank(AsrEngine* h, const short* pcm, int numSamples,
                      int sampleRate, float** outFeats);
int   asr_debug_logits(AsrEngine* h, const short* pcm, int numSamples,
                       int sampleRate, float** outFrames, int* outVocab);
void  asr_destroy(AsrEngine* h);
```

- 输入 16-bit 单声道 PCM；`sampleRate` 非 16k 时内部线性重采样
- 输出 UTF-8 中文文本；文本由引擎持有，`asr_free_text` 为空操作（兼容保留）
- 引擎非线程安全，App 侧单线程（单 executor）调用
- `asr_create_from_buffer` 中 MNN 不持有 buffer，SDK 内部保活拷贝

### 3.3 宿主构建与使用

```bash
cmake -S . -B build -DMNN_ROOT=/home/leixian/workspaces/projects/AIInfer/MNN \
      -DCMAKE_BUILD_TYPE=Release
cmake --build build -j16

export LD_LIBRARY_PATH=/home/leixian/workspaces/projects/AIInfer/MNN/build
./build/asr_cli --model models/asr_ctc.mnn --vocab models/vocab.txt --wav test.wav
./build/asr_cli ... --pcm raw.pcm --sr 16000          # 原始 PCM
./build/asr_cli ... --wav test.wav --dump-fbank f.bin # 调试: 导出特征
./build/asr_cli ... --wav test.wav --dump-logits l.bin# 调试: 导出 log_probs
```

### 3.4 样本一致性验证

```bash
$PY scripts/verify_samples.py --num 5   # C++ vs Python(ONNX) 文本对比
bash scripts/verify_all.sh              # fbank + logits + 文本 一键验证
```

实测：5/5 样本文本完全一致（字符错误率 0）。

## 4. Android App

### 4.1 交叉编译 MNN（arm64-v8a）

```bash
bash scripts/build_mnn_android.sh
# 产物 app/app/src/main/jniLibs/arm64-v8a/libMNN.so
# 参数: ANDROID_ABI=arm64-v8a, API 24, ARM82=ON, OPENCL=OFF, CONVERTER=OFF
# 注: MNN 源码 Arm82Functions.cpp 缺 <cmath>，脚本以 -DCMAKE_CXX_FLAGS="-include cmath" 注入，不改 MNN 源码
```

### 4.2 真机 asr_cli（SDK 侧真机证据，可选）

```bash
bash scripts/build_asr_cli_android.sh   # .build/asr_cli-android/asr_cli (arm64-v8a)
adb shell mkdir -p /data/local/tmp/asr
adb push app/app/src/main/jniLibs/arm64-v8a/libMNN.so .build/asr_cli-android/asr_cli \
         models/asr_ctc.mnn models/vocab.txt app/app/src/main/assets/test.wav /data/local/tmp/asr/
adb shell "cd /data/local/tmp/asr && chmod +x asr_cli && \
           LD_LIBRARY_PATH=/data/local/tmp/asr ./asr_cli --model asr_ctc.mnn --vocab vocab.txt --wav test.wav"
```

### 4.3 构建 App

```bash
cd app
JAVA_HOME=/home/leixian/workspaces/projects/Audio_APP/android-sdk/jdk17 \
    ../.tools/gradle-7.5/bin/gradle assembleDebug
# 产物 app/app/build/outputs/apk/debug/app-debug.apk
```

本机（无预装工具链）构建：`android-sdk/` 内含 platform-33 / build-tools 33.0.2 / NDK r25b / platform-tools；`app/repo-init.gradle` 将 google/central 仓库替换为 `dl.google.com` 与腾讯镜像（maven.google.com 直连超时）：

```bash
cd app && JAVA_HOME=<jdk17> <gradle-7.5>/bin/gradle -I repo-init.gradle \
    -PMNN_SRC_DIR=/workspace/project/MNN assembleDebug
```

JNI 层（`app/app/src/main/cpp/jni_asr.cpp`）：从 assets 读 `asr_ctc.mnn` / `vocab.txt` 后经 `asr_create_from_buffer` **内存加载、不落盘**；另提供 `nativeReadWavAsset` 解析 assets 示例 wav。

### 4.4 安装与验证

```bash
adb install -r app/app/build/outputs/apk/debug/app-debug.apk
adb shell am start -n com.audio.asr/.MainActivity
```

> ColorOS 需在手机上确认“USB 安装”；录音权限由 App 运行时申请（adb 代授被拒）。

App 功能：

- **实时波形展示**：自定义 `WaveformView`，进入界面即常驻 `AudioRecord`（onResume 启动 / onPause 停止），每 100ms 帧计算 RMS 振幅（×4 归一化限幅），滚动柱状波形持续显示（96dp），无需点击录音
- **开始录音 / 停止录音**：仅控制是否累积 PCM 用于识别（`capturing` 开关），16kHz 单声道 PCM16，上限 30s 自动停止
- **AGC 防截断**：音频源用 `VOICE_RECOGNITION`（ASR 标准源，增益平直）；软件 AGC 每 100ms 帧归一 RMS 至 0.12 满量程（增益范围 1/16~8，峰值限幅 0.95），音量突增立即压低、回落缓慢释放，避免大音量削波致 fbank 特征失真、CTC 提前截断
- **SpeexDSP 降噪**：每 100ms 录音帧先经 `speex_preprocess` 噪声抑制（10ms 子帧、默认 -15dB 抑噪），再做 AGC 归一；详见第 5 节
- **实时 VAD 状态展示**：波形下方 TextView 实时显示 silero-vad 静音检测结果（说话中/静音 + 概率，带迟滞防抖）；详见 6.4 节
- **识别示例音频**：debug 版入口，识别 assets 内 `test.wav`（与录音同一条链路）
- 状态行：引擎加载中 / 就绪 / 失败原因 / 识别耗时；结果区显示中文文本，空结果提示“未识别到语音”

真机实测（设备 1dcb4d68，Android 14）：

| 场景 | 结果 | 耗时 |
| --- | --- | --- |
| 引擎加载（assets 内存加载） | 就绪 | — |
| 示例音频识别 | 文本与参考完全一致 | 30ms |
| 麦克风录音 → 识别展示 | 正常输出（环境音为乱码属 CTC 无 VAD 正常现象），不崩溃 | 115ms |
| 实时波形（设备 3B6F6BE8GCL06067，PLC110） | 录音时蓝色柱状波形随语音滚动，静音显示中轴圆点，识别正常 | 21ms |

## 5. SpeexDSP 集成（语音信号处理）

结论：**SpeexDSP 可用 NDK 编译为 Android 原生库供 App 调用**——纯 C 实现、无外部依赖、自带 CMake 构建（上游 `CMakeLists.txt`），交叉编译一次通过（NDK r25b / API 24 / arm64-v8a）。本工程已将其**噪声抑制**接入录音链路。

### 5.1 独立交叉编译（验证用，可选）

```bash
bash scripts/build_speexdsp_android.sh          # 默认 arm64-v8a，静态库 + 动态库
# 产物: .build/speexdsp-android/arm64-v8a/static/libspeexdsp.a
#       .build/speexdsp-android/arm64-v8a/shared/libspeexdsp.so
```

源码 `third_party/speexdsp` 缺失时脚本自动 clone（github 直连失败走 127.0.0.1:7897 代理）。动态库可放入任意 Android 工程 jniLibs 后 `System.loadLibrary("speexdsp")` 调用；本工程 App 采用源码集成（5.2），无需预编译产物。

### 5.2 App 集成（源码编译 + JNI）

- `app/app/src/main/cpp/CMakeLists.txt`：`add_subdirectory(third_party/speexdsp)` 编译为静态库（开 PIC）链入 `libasr_jni.so`；源码目录可用 `-DSPEEXDSP_DIR` 覆盖
- `app/app/src/main/cpp/jni_dsp.cpp` + `DspJni.java`：预处理器封装
  - `nativeDspCreate(sampleRate, frameSize)`：创建 `SpeexPreprocessState`（默认 denoise 开启、AGC/VAD/dereverb 关闭——增益归一仍由 App 软件 AGC 负责，二者互补）
  - `nativeDspProcessFrame(handle, pcm, offset, len)`：按 frameSize 切子帧原地降噪（官方建议 10-20ms/帧，16k 下 160 点；不足一帧的尾部不处理）
  - `nativeDspDestroy(handle)`
- 录音链路（`MainActivity.micLoop`）：每 100ms 帧 → SpeexDSP 降噪 → 软件 AGC 归一 → 波形显示 / 识别累积

回声消除（`speex_echo_*`）、重采样（`speex_resampler_*`）、jitter buffer 等模块可按同样方式封装扩展。

## 6. silero-vad 评估与实测（Android 静音检测）

### 6.1 项目介绍

[silero-vad](https://github.com/snakers4/silero-vad) 是 Silero 团队开源的预训练语音活动检测（VAD）模型，用于流式语音/静音判别：

- **MIT 许可**，无遥测、无密钥、无过期（`models/silero_vad.LICENSE`）
- 模型约 2MB（v5 ONNX 2.2MB），支持 8000/16000 Hz，训练语料覆盖 6000+ 语言
- 单 CPU 线程处理一块音频（30ms+）< 1ms，适合实时流式场景与移动端
- 以 PyTorch JIT / ONNX 发布，可在任何 PyTorch / ONNX Runtime 支持的平台上运行（含 Android via onnxruntime-android AAR）
- v5 流式接口：每次喂入 512 样点（32ms@16k）+ 64 样点历史 context（输入共 576 点），内部维护 LSTM state `[2,1,128]` 跨块传递，输出当前块语音概率 `[0,1]`，阈值 0.5 判定

### 6.2 能否在 Android 上运行：**可以**（本工程已真机实测）

两条集成路径：

1. **官方推荐路径**：`com.facebook.soloader` 生态的 onnxruntime-android AAR（maven `com.microsoft.onnxruntime:onnxruntime-android`），直接加载官方 `silero_vad.onnx`，Java/Kotlin 封装流式循环即可，零模型改动。
2. **本工程 MNN 路径（已实测）**：与现有 ASR 共用 libMNN.so，无需引入第二个推理运行时。

MNN 路径的两个关键改造（`scripts/silero_vad_convert.py` 一步完成）：

- **静态内联消除控制流**：官方 ONNX 主图仅 `Constant/Equal/If` 三个节点，`If` 按 `sr` 在 8k/16k 两个分支间选择（旧版 MNNConvert 报 `These Op Not Support: ONNX::If`；v4 分支内还有 4 层嵌套 If）。将 sr=16000 的 `then_branch` 拷贝进主图并删除 `If`，分支内无嵌套控制流，剩余算子（Conv/Gemm/LSTM 拆解后的标准算子）MNN 全部原生支持
- **固定输入形状**：v5 ONNX 输入维度标记为 0（动态），MNNConvert 优化器会段错误；固化为 `input [1,576]`、`state [2,1,128]` 后转换通过

另外注意：本工程 `/workspace/project/MNN` 源码已支持 If（12-24 更新），但旧 build 目录里的 MNNConvert 是旧二进制——转换器需与源码匹配，用 `scripts/silero_vad_convert.py` 时指向新编译的 MNNConvert 即可。

### 6.3 实测结果

| 环境 | 推理后端 | 单块耗时(512样本) | 语音段判定 |
| --- | --- | --- | --- |
| 宿主 x86_64 | onnxruntime 1.23.2 | 0.09 ms | 0.61s–2.78s |
| 宿主 x86_64 | MNN（新编 Release） | 0.056 ms | 同上 |
| 真机 arm64（3B6F6BE8GCL06067） | MNN（`build_mnn_android.sh` 新产物） | 0.081 ms | 同上 |

数值对齐（onnxruntime 为基准，test.wav 105 块逐块对比概率）：

- 内联 ONNX vs 原 v5 ONNX：**max_abs_diff = 0**（逐位一致）
- MNN（宿主/真机）vs ONNX：max_abs_diff = 3.7e-2（概率域），105 块语音判定（阈值 0.5）**零失配**
- VAD 决策不受该量级浮点差异影响

复现步骤：

```bash
# 1. 下载官方模型（github 受限走代理）与 onnx
curl -sSL -x http://127.0.0.1:7897 -o /tmp/silero_vad.onnx \
    https://github.com/snakers4/silero-vad/raw/master/src/silero_vad/data/silero_vad.onnx
# 2. 内联 + 转 MNN（模型已在 models/silero_vad.mnn，此步为复现）
/workspace/software/miniconda3/envs/env_MNN/bin/python scripts/silero_vad_convert.py \
    /tmp/silero_vad.onnx <MNNConvert> models/silero_vad.mnn
# 3. 流式验证（tools/vad_cli.cpp，宿主/Android 同源码）
g++ -O2 -std=c++17 tools/vad_cli.cpp -I <MNN源码>/include -L <libMNN目录> -lMNN -o vad_cli
LD_LIBRARY_PATH=<libMNN目录> ./vad_cli \
    --model models/silero_vad.mnn --wav app/app/src/main/assets/test.wav
```

`tools/vad_cli.cpp` 为独立验证工具：读 16k 单声道 wav，按 512+64 context 流式推理，打印每块概率与语音占比；NDK 交叉编译同 `vad_cli` 推真机运行（`/data/local/tmp/asr`）。要点：**state 输出 `stateN` 必须回填为下一块的 `state` 输入**，否则每块概率互相独立、无法形成语音段。

接入 App 录音链路的方式（后续任务）：`micLoop` 每 100ms 帧切 3 个 512 块喂 VAD，概率>0.5 连续 N 块判定开始说话、<0.5 连续 M 块判定静音，用于控制 PCM 累积起点/终点（替代/增强现有 CTC 无 VAD 的问题）。

### 6.4 App 集成：VAD 结果 TextView 实时展示（12-26 已完成）

- **模型**：`models/silero_vad.mnn`（1.25MB）放入 `app/app/src/main/assets/`，内存加载不落盘
- **JNI**：`app/app/src/main/cpp/jni_vad.cpp` + `VadJni.java`
  - `nativeVadCreate(assets)`：assets 读 `silero_vad.mnn`，MNN 单线程 session（与 asr_jni 同库）
  - `nativeVadProcess(handle, pcm, offset, len)`：喂任意长度 PCM（100ms=1600 点），内部按 512 点切块、64 点滚动 context、`stateN` 回填 state，返回最近一块语音概率 [0,1]
  - `nativeVadDestroy(handle)`
- **链路位置**：`MainActivity.micLoop` 中每 100ms 帧依次 SpeexDSP 降噪 → AGC → VAD → 波形/识别累积（VAD 与识别同信号）
- **UI**：波形下方新增 `vad_text` TextView，带迟滞防抖——概率>0.5 连续 3 帧（≈300ms）判定"说话中"（绿色），<0.5 连续 6 帧回落"静音"（灰色），每帧刷新概率值
- **生命周期**：与 SpeexDSP 一致，micLoop 内创建/销毁（micThread 专属，无跨线程竞争）

真机实测（设备 3B6F6BE8GCL06067，Android 14）：

| 场景 | 结果 |
| --- | --- |
| 静音环境 | "VAD：静音（概率 0.06）"，灰色 |
| 对麦克风说话 | "VAD：说话中（概率 0.59+）"，绿色，与波形起伏一致 |
| 引擎加载 | assets 内存加载即就绪，无异常日志 |

## 6.5 Whisper-tiny (MNN) 部署与 App 集成（12-30 已完成）

模型来源：`/media/leixian/Ventoy/models/whisper-tiny`（HF `openai/whisper-tiny`，4 层 encoder/decoder、d_model=384、80 mel、51865 词表）。

**转换流程**（`scripts/export_whisper_onnx.py`，导出后可按下面命令转 MNN）：

```bash
PYTHONPATH=/tmp/pylibs $PY scripts/export_whisper_onnx.py
MNN=/home/leixian/workspaces/projects/AIInfer/MNN/build/MNNConvert
$MNN -f ONNX --modelFile models/whisper_encoder.onnx \
     --MNNModel models/whisper_encoder.mnn --optimizeLevel 1 --weightQuantBits 8
$MNN -f ONNX --modelFile models/whisper_decoder.onnx \
     --MNNModel models/whisper_decoder.mnn --optimizeLevel 1 --weightQuantBits 8
cp models/whisper_*.mnn models/whisper_mel_filters.bin models/whisper_pos_emb.bin \
   models/whisper_vocab.txt app/app/src/main/assets/
```

拆成两个 ONNX 图以规避 MNN 对动态控制流/动态 cache 长度的限制：

| 模型 | 输入 | 输出 |
| --- | --- | --- |
| encoder | `mel` float32 `[1,80,3000]` | `cross_k`, `cross_v` float32 `[4,1,6,1500,64]` |
| decoder | `tokens` int64 `[1,1]`、`self_k/self_v` `[4,1,6,448,64]`、`cross_k/cross_v` `[4,1,6,1500,64]`、`attn_mask` `[1,1,1,449]`、`pos_emb` `[1,1,384]` | `logits` `[1,1,51865]`、`self_k_new/self_v_new` `[4,1,6,449,64]` |

- KV cache 固定 448 槽 + additive mask 选择有效历史与当前 token，全静态形状，避免 MNN 动态 `resizeTensor` 计算错误。
- `attn_mask` / `pos_emb` 由 C++ 侧构造，ONNX 内无 `If`/动态 `arange`/`Gather` 索引。
- 8-bit 权重量化后 `encoder 11MB + decoder 104MB`（fp32 共 220MB），APK 约 100MB。

**C++ SDK**（`sdk/include/whisper_sdk.h`、`sdk/src/whisper_sdk.cpp`）与 JNI（`jni_whisper.cpp`、`WhisperJni.java`）：

- 前端严格复刻 HF `WhisperFeatureExtractor`：16k 单声道补/截 30s、reflect pad 200、周期 Hann(400)、STFT hop 160、80 维 mel 滤波器（`whisper_mel_filters.bin`，`[80,201]`）、`log10` 后截断 `max-8` 再 `(x+4)/4`。
- 解码：forced ids `<|startoftranscript|> <|zh|> <|transcribe|> <|notimestamps|>`，贪心 + `suppress_tokens`，遇 `<|endoftext|>` 停止。
- 输出：GPT-2 byte-level BPE 反解（`whisper_vocab.txt` + 代码内 `bytes_to_unicode` 逆表）。
- 宿主验证：`g++ -std=c++17 -I sdk/include -I <MNN>/include tools/whisper_cli.cpp sdk/src/whisper_sdk.cpp -L <MNN>/build -lMNN -o build/whisper_cli && ./build/whisper_cli app/app/src/main/assets/test.wav models`。

**一致性验证**：宿主 fp32 / int8 MNN 与 transformers `generate()` 的 token 序列完全相同，示例音频输出「身為黃金是個秀鄉朋友」；App 新增「Whisper 识别示例」按钮（懒加载引擎，与 CTC 链路独立），真机识别耗时 ~2.9s，输出一致。

## 7. 常见问题

| 现象 | 原因 / 解决 |
| --- | --- |
| Gradle 报 `Could not find CMAKE_ROOT` | `android-sdk/cmake/3.22.1/share/cmake-3.22` 缺失（cmake-data 未装） |
| Gradle 报 `Could not find ninja` | `android-sdk/cmake/3.22.1/bin/ninja` 缺失（PyPI ninja wheel 拷入） |
| `JdkImageTransform` 失败 | JDK 11 jlink bug，改用工程内 JDK 17 运行 Gradle |
| `licenses` 校验失败 | 写入 `android-sdk/licenses/android-sdk-license` 三个 hash |
| MNN 交叉编译 `std::sqrt` 报错 | `-DCMAKE_CXX_FLAGS="-include cmath"`（build_mnn_android.sh 已含） |
| verify 脚本输出混入 MNN 库信息 | MNN 打印进 stdout，脚本取最后一行为识别文本 |

## 8. 依赖与外部资源（只读引用，不修改）

- MNN 源码/转换工具：`/home/leixian/workspaces/projects/AIInfer/MNN`
- ONNX 模型与词表：`/home/leixian/workspaces/projects/PytorchProject/models`（CTC）、`/media/leixian/Ventoy/models/whisper-tiny`（Whisper）
- 测试音频：ST-CMDS（`/media/leixian/Ventoy/DataSets/asr_datasets/`）
- conda 参考环境：`env_MNN`
- SpeexDSP 源码：`third_party/speexdsp`（`scripts/build_speexdsp_android.sh` 自动 clone，不入库）
- silero-vad ONNX 模型：github `snakers4/silero-vad`（MIT，转换脚本 `scripts/silero_vad_convert.py`；MNN 产物 `models/silero_vad.mnn`）
