// JNI 桥接：SpeexDSP 语音信号处理（预处理器：降噪 / AGC / VAD / 回声残留抑制）
// 本项目用法：录音链路每帧做噪声抑制（预处理默认开启 denoise、关闭 agc/vad，
// 增益归一由 App 侧软件 AGC 负责）
#include <jni.h>
#include <android/log.h>

#include <speex/speex_preprocess.h>

#define LOG_TAG "asr_jni"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

struct DspState {
    SpeexPreprocessState* st;
    int frameSize;  // 每子帧采样点数，run 要求与之严格一致
};

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_audio_asr_DspJni_nativeDspCreate(JNIEnv*, jclass, jint sampleRate, jint frameSize) {
    if (sampleRate <= 0 || frameSize <= 0) return 0;
    SpeexPreprocessState* st = speex_preprocess_state_init(frameSize, sampleRate);
    if (!st) {
        LOGE("speex_preprocess_state_init(%d, %d) failed", frameSize, sampleRate);
        return 0;
    }
    // 默认：denoise 开启（最大抑噪 -15dB），agc/vad/dereverb 关闭；
    // 如需更强抑噪可 speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_NOISE_SUPPRESS, &db)
    return reinterpret_cast<jlong>(new DspState{st, frameSize});
}

extern "C" JNIEXPORT void JNICALL
Java_com_audio_asr_DspJni_nativeDspProcessFrame(JNIEnv* env, jclass, jlong handle,
                                                jshortArray pcm, jint offset, jint len) {
    auto* h = reinterpret_cast<DspState*>(handle);
    if (!h || !pcm || offset < 0 || len <= 0) return;
    if (offset + len > env->GetArrayLength(pcm)) return;
    spx_int16_t* buf = env->GetShortArrayElements(pcm, nullptr);
    spx_int16_t* p = buf + offset;
    // 按 frameSize 切子帧逐帧处理（官方建议 10-20ms/帧），不足一帧的尾部原样保留
    for (int i = 0; i + h->frameSize <= len; i += h->frameSize) {
        speex_preprocess_run(h->st, p + i);
    }
    env->ReleaseShortArrayElements(pcm, buf, 0);  // 0: 处理结果写回 Java 数组
}

extern "C" JNIEXPORT void JNICALL
Java_com_audio_asr_DspJni_nativeDspDestroy(JNIEnv*, jclass, jlong handle) {
    auto* h = reinterpret_cast<DspState*>(handle);
    if (!h) return;
    speex_preprocess_state_destroy(h->st);
    delete h;
}