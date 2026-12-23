// ASR C++ SDK 对外接口（宿主 CLI 与 Android JNI 共用）
#pragma once

#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct AsrEngine AsrEngine;

/*
 * 创建识别引擎
 * mnnPath / vocabPath: 模型与词表文件路径
 * numThreads: MNN CPU 线程数（<=0 时取 4）
 * 返回 NULL 表示失败，可用 asr_last_error 查看原因
 */
AsrEngine* asr_create(const char* mnnPath, const char* vocabPath, int numThreads);

/*
 * 从内存 buffer 创建引擎（模型不落盘，Android assets 用）
 * mnnBuf/mnnSize: .mnn 文件内容; vocabData/vocabLen: 词表 UTF-8 文本
 */
AsrEngine* asr_create_from_buffer(const void* mnnBuf, size_t mnnSize,
                                  const char* vocabData, size_t vocabLen,
                                  int numThreads);

/*
 * 识别 16-bit 单声道 PCM
 * sampleRate 非 16000 时内部线性重采样
 * 返回 UTF-8 文本（调用方用 asr_free_text 释放）；失败返回 NULL
 */
const char* asr_recognize_pcm16(AsrEngine* h, const short* pcm, int numSamples,
                                int sampleRate);

/* 释放 asr_recognize_pcm16 返回的文本 */
void asr_free_text(const char* text);

/* 最近一次错误的描述（线程内有效） */
const char* asr_last_error(AsrEngine* h);

/* 特征调试：返回特征帧数，并把 (T*80) 个 float 写入 *outFeats（调用方 free()） */
int asr_debug_fbank(AsrEngine* h, const short* pcm, int numSamples,
                    int sampleRate, float** outFeats);

/* logits 调试：返回帧数，*outVocab 为词表维数，*outFrames 为 log_probs 数据（行优先，调用方 free） */
int asr_debug_logits(AsrEngine* h, const short* pcm, int numSamples,
                     int sampleRate, float** outFrames, int* outVocab);

void asr_destroy(AsrEngine* h);

#ifdef __cplusplus
}
#endif
