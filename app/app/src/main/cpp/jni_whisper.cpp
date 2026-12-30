// JNI 桥接：Whisper MNN 模型 assets 内存加载 + PCM 识别
#include <jni.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <android/log.h>

#include <string>
#include <vector>

#include "whisper_sdk.h"

#define LOG_TAG "whisper_jni"
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

bool read_asset(AAssetManager* mgr, const char* path, std::vector<char>& out) {
    AAsset* asset = AAssetManager_open(mgr, path, AASSET_MODE_BUFFER);
    if (!asset) return false;
    const off_t len = AAsset_getLength(asset);
    out.resize(static_cast<size_t>(len));
    const int got = AAsset_read(asset, out.data(), static_cast<size_t>(len));
    AAsset_close(asset);
    return got == static_cast<int>(len);
}

void set_err(JNIEnv* env, jobjectArray errOut, const char* msg) {
    if (errOut && env->GetArrayLength(errOut) > 0) {
        env->SetObjectArrayElement(errOut, 0, env->NewStringUTF(msg));
    }
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_audio_asr_WhisperJni_nativeCreate(JNIEnv* env, jclass, jobject assetManager,
                                           jint numThreads, jobjectArray errOut) {
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    if (!mgr) { set_err(env, errOut, "null AssetManager"); return 0; }
    std::vector<char> enc, dec, mel, pos, vocab;
    if (!read_asset(mgr, "whisper_encoder.mnn", enc) ||
        !read_asset(mgr, "whisper_decoder.mnn", dec) ||
        !read_asset(mgr, "whisper_mel_filters.bin", mel) ||
        !read_asset(mgr, "whisper_pos_emb.bin", pos) ||
        !read_asset(mgr, "whisper_vocab.txt", vocab)) {
        LOGE("read whisper assets failed");
        set_err(env, errOut, "read whisper assets failed");
        return 0;
    }
    WhisperBuffers b{enc.data(), enc.size(), dec.data(), dec.size(),
                     mel.data(), mel.size(), pos.data(), pos.size(),
                     vocab.data(), vocab.size()};
    WhisperEngine* h = whisper_create_from_buffers(&b, numThreads);
    if (!h) {
        set_err(env, errOut, whisper_last_error(nullptr));
        return 0;
    }
    return reinterpret_cast<jlong>(h);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_audio_asr_WhisperJni_nativeRecognize(JNIEnv* env, jclass, jlong handle,
                                              jshortArray pcm, jint sampleRate) {
    auto* h = reinterpret_cast<WhisperEngine*>(handle);
    if (!h || !pcm) return nullptr;
    const jsize n = env->GetArrayLength(pcm);
    jshort* buf = env->GetShortArrayElements(pcm, nullptr);
    const char* text = whisper_recognize_pcm16(h, buf, n, sampleRate);
    env->ReleaseShortArrayElements(pcm, buf, JNI_ABORT);
    return text ? env->NewStringUTF(text) : nullptr;
}

extern "C" JNIEXPORT void JNICALL
Java_com_audio_asr_WhisperJni_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    whisper_destroy(reinterpret_cast<WhisperEngine*>(handle));
}
