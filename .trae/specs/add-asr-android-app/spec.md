# Android 端语音识别 App 规格

## Why
已有的轻量中文 ASR（Conformer-CTC，ONNX）只能跑在 PC 的 PyTorch/ONNX 上。本任务把它落到手机上：模型转成 MNN、推理封装成可复用 C++ SDK，并做一个真正能录音、能把说的话显示成文字的 Android App。

## What Changes
- 新增模型转换产物：`asr_ctc.onnx` → `asr_ctc.mnn`（MNN 3.6.2 格式），随工程提供 `vocab.txt` 与部署配置。
- 新增 C++ SDK（`sdk/`）：Kaldi 风格 80 维 fbank 前端 + 语句级 CMVN + MNN 推理 + CTC 贪心解码，对外提供 C API 与 `asr_cli` 命令行工具。
- 新增 Android App（`app/`）：`AudioRecord` 16kHz 单声道录音，点击开始/停止录音，停止后本地识别并在界面展示文字。
- 新增构建/验证脚本（`scripts/`）：模型转换、宿主构建、MNN Android 交叉编译、宿主机与真机端到端校验。

## Impact
- 受影响能力：模型部署（ONNX→MNN）、C++ 推理 SDK、Android 录音与识别展示。
- 受影响代码：新建工程 `/home/leixian/workspaces/projects/Audio_APP`（当前仅有 `prompt.md`）。
- 复用但**不修改**的外部资源：`/home/leixian/workspaces/projects/AIInfer/MNN`（MNN 源码与 `build/MNNConvert`、`build/libMNN.so`）、`/home/leixian/workspaces/projects/ASR`（模型/词表/参考实现）、`/home/leixian/workspaces/projects/ndk-samples`（仅作写法参考）。
- 环境前置：宿主家目录不可写，SDK 全部装在工程目录 `android-sdk/`（含 cmdline-tools、JDK 17、`platforms;android-33`、`build-tools;33.0.2`、`cmake;3.22.1`、`ndk;25.1.8937393`）；Python 参考环境使用 conda `env_MNN`（位于 `/home/leixian/workspaces/software/miniconda3`，torch CPU 2.14 + onnxruntime），torchaudio 以 `pip --target /tmp/pylibs` 补充；已连接真机 `1dcb4d68`（arm64-v8a / Android 14 / SDK 34）用于真机验证。

## 架构与约定

### 目录结构
```
Audio_APP/
├── CMakeLists.txt              # 宿主构建入口（asr_sdk + asr_cli）
├── sdk/                        # C++ SDK
│   ├── include/asr_sdk.h       # 对外 C API（JNI 也只用这套接口）
│   └── src/{asr_sdk.cpp,fbank.cpp,fbank.h,ctc_decoder.cpp,ctc_decoder.h,vocab.cpp}
├── tools/asr_cli.cpp           # 宿主/真机命令行：wav -> 文本
├── scripts/                    # 转换、构建、校验脚本
├── models/{asr_ctc.mnn,vocab.txt,deploy_config.json}
└── app/                        # Android 工程（Gradle 7.5 + AGP 7.4.2 + Java 11）
    └── app/src/main/{java,cpp,jniLibs,assets,res,AndroidManifest.xml}
```

### 模型接口（已实测）
| 项 | 值 |
| --- | --- |
| 输入 | `fbank` float32 `[1, T, 80]`；`input_lengths` int64 `[1]` |
| 输出 | `log_probs` float32 `[1, T/4, 3317]`；`output_lengths` int64 `[1]` |
| 词表 | `vocab.txt` 3317 行，首行 `<blk>`，blank_id = 0 |
| 下采样 | 两层 stride-2 卷积，输出长度 = ceil(ceil(T/2)/2) |

### 前端参数（必须与训练一致）
采样率 16000、帧长 25ms（400 点）、帧移 10ms（160 点）、mel 维数 80、`low_freq=20`、`high_freq=0`（=Nyquist）、Povey 窗、512 点 FFT、预加重 0.97、去直流、`snip_edges=true`（帧数 = (N-400)/160+1）、mel 滤波器按 Kaldi 公式在线性 mel 域等距三角分布、每帧取 `log(max(energy, 1.1921e-7))`。
语句级 CMVN：`(x - mean) / max(std, 1e-5)`，其中 `std` 为按时间维的**无偏**标准差（分母 n-1），与 `asr_dataset.py` 中 `feats.std(0)` 行为一致。

### C API
```c
typedef struct AsrEngine AsrEngine;
AsrEngine* asr_create(const char* mnnPath, const char* vocabPath, int numThreads);
const char* asr_recognize_pcm16(AsrEngine* h, const short* pcm, int numSamples, int sampleRate);
void  asr_free_text(const char* text);
void  asr_destroy(AsrEngine* h);
```
约束：`pcm` 为 16-bit 单声道；`sampleRate` 非 16k 时做线性重采样；返回 UTF-8 字符串；引擎非线程安全（App 单线程使用）。

### Android App 行为
- 权限：`RECORD_AUDIO`（运行时申请）。
- 录音：`AudioRecord`，`MIC` 源，16000Hz、单声道、`ENCODING_PCM_16BIT`，`startRecording`/`stop`，录音时长上限 30s 自动停止。
- 展示：状态行（引擎加载中/就绪/失败、推理耗时）+ 识别结果 `TextView`；空白或纯静音给出“未识别到语音”。
- 模型：`assets/asr_ctc.mnn`、`assets/vocab.txt` 由 JNI 以内存缓冲交给 MNN 的 `createFromBuffer`，不落盘。
- 便于自动化验证：`BuildConfig.DEBUG` 下显示“识别示例音频”按钮，用 `assets/test.wav`（取自 ST-CMDS 一条）走与录音完全相同的识别链路。

### 构建工具链
Gradle 7.5（本机已有 wrapper 缓存）、AGP 7.4.2、Java 11、`compileSdk 33`、`minSdk 24`、`targetSdk 33`、NDK 25.1.8937393、CMake 3.22.1；STL `c++_shared`；MNN 以 `libMNN.so`（arm64-v8a，静态构图参数 `MNN_BUILD_SHARED_LIBS=ON`、`MNN_ARM82=ON`、`MNN_OPENCL=OFF`、`MNN_BUILD_CONVERTER=OFF`）放入 `jniLibs/arm64-v8a`。

## ADDED Requirements

### Requirement: 模型格式转换
系统 SHALL 提供脚本把 `asr_ctc.onnx` 转成 MNN 模型并放到 `models/`，同时给出可复现的校验方式。

#### Scenario: 转换并数值对齐
- **WHEN** 执行 `scripts/convert_model.sh`
- **THEN** 生成 `models/asr_ctc.mnn`，其 `log_probs` 与 ONNX Runtime 同输入结果在 CTC 解码候选区（每帧 top-10 概率窗口）最大绝对误差 ≤ 1e-3，且每帧 argmax 完全一致（log_softmax 深尾部的浮点实现差异不计入）

### Requirement: C++ 推理 SDK
系统 SHALL 提供不依赖 JNI 的 C++ SDK，输入 16-bit PCM 或 wav，输出中文识别文本。

#### Scenario: 前端一致性
- **WHEN** 用同一 wav 分别跑 C++ fbank 与训练侧 `torchaudio.compliance.kaldi.fbank`（同参数、同 CMVN）
- **THEN** 特征最大绝对误差 ≤ 1e-3

#### Scenario: 命令行识别
- **WHEN** 执行 `asr_cli --model models/asr_ctc.mnn --vocab models/vocab.txt --wav <ST-CMDS wav>`
- **THEN** 打印识别文本，且与 Python(ONNX) 参考流程结果一致（字符错误率 0；至少 5 条样本全对）

### Requirement: Android 语音录音
系统 SHALL 在 Android App 中通过麦克风录音并给出可见的录音状态。

#### Scenario: 录音
- **WHEN** 用户授予录音权限并点击“开始录音”
- **THEN** 按钮变为“停止录音”，界面提示录音中；再次点击后录音结束并进入识别

### Requirement: 语音识别文字展示
系统 SHALL 把录到的语音在设备本地识别为文字并显示在 App 上。

#### Scenario: 端到端识别
- **WHEN** 录音结束（或点击“识别示例音频”）
- **THEN** App 在无网络条件下显示识别文本与推理耗时；识别失败时显示明确错误信息而非崩溃

## MODIFIED Requirements
无（新建工程，无既有需求被修改）。

## REMOVED Requirements
无。
