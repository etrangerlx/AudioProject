# 背景

MNN android 推理源码：/workspace/project/MNN，python子环境可以使用conda activate env_MNN 
ASR onnx 模型:/workspace/project/PytorchProject/models
项目工作目录是当前文件下同级目录
 如果访问github.com受限，可以使用代理：http://127.0.0.1:7897
# 任务(2026-12-23)
1. 模型转化成mnn格式，并将模型推理封装成C++ SDK;
3. android app 实现语音录音；
4. android app 将录下来的语音识别成文字展示在app上；
# 任务(2026-12-25)
1. android app 新增语音实时波形展示
2. 介绍一下github [SpeexDSP](https://github.com/xiph/speexdsp) 这个项目
3. SpeexDSP 库能否编译成android接口调用，用于语音信号的处理
4. https://github.com/snakers4/silero-vad 项目能否在android上运行，用于语音信号的静音检测
# 任务(2026-12-26)
1. android UI 新建一个textview显示当前VAD结果
# 任务(2026-12-30)
1. ASR onnx 模型更新了，帮我把模型更新到android app上
2. /media/leixian/Ventoy/models/whisper-tiny 帮我把whisper以mnn部署到android app上
