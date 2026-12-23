# Checklist

- [x] `models/asr_ctc.mnn` 与 `models/vocab.txt` 存在，且转换脚本可复现（`scripts/convert_model.sh`）
- [x] MNN 推理的 `log_probs` 与 ONNX Runtime 同输入结果在 CTC 候选区最大绝对误差 ≤ 1e-3（实测 9.1e-5），argmax 100% 一致（`scripts/verify_logits.py`）
- [x] C++ fbank 与 torchaudio Kaldi 参考特征（同参数 + 同 CMVN）最大绝对误差 ≤ 1e-3（实测 7.7e-4，帧数一致）（`scripts/verify_fbank.py`）
- [x] `sdk/include/asr_sdk.h` 提供 `asr_create` / `asr_recognize_pcm16` / `asr_free_text` / `asr_destroy`（另含 buffer 创建、错误查询、fbank/logits 调试接口）
- [x] 宿主 `asr_cli` 可对 ST-CMDS wav 输出中文文本，且与 Python(ONNX) 参考文本字符错误率 0（5/5 样本，`scripts/verify_samples.py`）
- [x] `libMNN.so`（arm64-v8a）与 `libasr_jni.so` 被打包进 APK（BUILD SUCCESSFUL，36 tasks）
- [x] App 运行时申请 `RECORD_AUDIO`，使用 16kHz 单声道 `AudioRecord` 录音并显示录音状态（真机录音 6s+ 验证）
- [x] 停止录音后 App 在本地完成识别并把文字显示在界面上（115ms / 约15s 音频；噪声输入输出乱码但不崩溃；失败显示明确提示）
- [x] APK 成功安装并启动于设备 `1dcb4d68`，界面显示引擎就绪（evidence/device_ready.png）
- [x] 真机"识别示例音频"得到的文本与参考文本一致（"神问黄军是个休香朋友"，30ms，evidence/device_sample_recognized.png）
- [x] 真机 `asr_cli`（arm64-v8a）对同一 wav 的识别结果与宿主结果一致（`/data/local/tmp/asr/`）
