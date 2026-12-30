// Whisper (MNN) C++ SDK 对外接口（宿主 CLI 与 Android JNI 共用）
#pragma once

#include <cstddef>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct WhisperEngine WhisperEngine;

typedef struct WhisperBuffers {
    const void* encoder; size_t encoderSize;
    const void* decoder; size_t decoderSize;
    const void* melFilters; size_t melFiltersSize;  // float32 [80,201]
    const void* posEmb; size_t posEmbSize;          // float32 [448,384]
    const char* vocab; size_t vocabSize;            // UTF-8, 51865 lines
} WhisperBuffers;

/* 从内存创建引擎（模型不落盘，Android assets 用）；失败返回 NULL */
WhisperEngine* whisper_create_from_buffers(const WhisperBuffers* bufs, int numThreads);

/* 从文件路径创建引擎；失败返回 NULL */
WhisperEngine* whisper_create(const char* encoderPath, const char* decoderPath,
                              const char* melFiltersPath, const char* posEmbPath,
                              const char* vocabPath, int numThreads);

/* 识别 16-bit 单声道 PCM（最长 30s，超出截断）；返回 UTF-8 文本，失败返回 NULL */
const char* whisper_recognize_pcm16(WhisperEngine* h, const short* pcm, int numSamples,
                                    int sampleRate);

/* 最近一次错误描述 */
const char* whisper_last_error(WhisperEngine* h);

void whisper_destroy(WhisperEngine* h);

#ifdef __cplusplus
}
#endif
