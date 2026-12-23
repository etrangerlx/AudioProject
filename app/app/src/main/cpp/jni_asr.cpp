// JNI 桥接：assets 模型内存加载 + PCM 识别
#include <jni.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <android/log.h>

#include <cstring>
#include <string>
#include <vector>

#include "asr_sdk.h"

#define LOG_TAG "asr_jni"
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)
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

// 解析 16-bit PCM wav 字节流 -> 采样点（mono 直取，stereo 平均）
bool parse_wav(const std::vector<char>& data, std::vector<short>& pcm, int& sample_rate) {
    auto need = [&](size_t n) { return data.size() >= n; };
    if (!need(44) || memcmp(data.data(), "RIFF", 4) != 0 || memcmp(data.data() + 8, "WAVE", 4) != 0)
        return false;

    short fmt_tag = 0, channels = 0, bits = 0;
    unsigned rate = 0;
    size_t data_off = 0, data_size = 0;
    const unsigned char* p = reinterpret_cast<const unsigned char*>(data.data());
    size_t pos = 12;
    while (pos + 8 <= data.size()) {
        const char* id = data.data() + pos;
        const unsigned sz = static_cast<unsigned>(p[pos + 4]) | (static_cast<unsigned>(p[pos + 5]) << 8) |
                            (static_cast<unsigned>(p[pos + 6]) << 16) | (static_cast<unsigned>(p[pos + 7]) << 24);
        if (memcmp(id, "fmt ", 4) == 0 && sz >= 16) {
            const unsigned char* f = p + pos + 8;
            fmt_tag = static_cast<short>(f[0] | (f[1] << 8));
            channels = static_cast<short>(f[2] | (f[3] << 8));
            rate = f[4] | (f[5] << 8) | (f[6] << 16) | (f[7] << 24);
            bits = static_cast<short>(f[14] | (f[15] << 8));
        } else if (memcmp(id, "data", 4) == 0) {
            data_off = pos + 8;
            data_size = std::min<size_t>(sz, data.size() - data_off);
        }
        pos += 8 + sz + (sz & 1);
    }
    if (fmt_tag != 1 || bits != 16 || data_size == 0) return false;
    sample_rate = static_cast<int>(rate);

    const short* s = reinterpret_cast<const short*>(data.data() + data_off);
    const size_t n = data_size / 2;
    if (channels <= 1) {
        pcm.assign(s, s + n);
    } else {
        pcm.reserve(n / channels);
        for (size_t i = 0; i + channels <= n; i += channels) {
            int acc = 0;
            for (int c = 0; c < channels; ++c) acc += s[i + c];
            pcm.push_back(static_cast<short>(acc / channels));
        }
    }
    return true;
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_audio_asr_AsrJni_nativeCreate(JNIEnv* env, jclass, jobject assetManager,
                                       jint numThreads, jobjectArray errOut) {
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    if (!mgr) return 0;

    std::vector<char> mnn, vocab;
    if (!read_asset(mgr, "asr_ctc.mnn", mnn) || !read_asset(mgr, "vocab.txt", vocab)) {
        LOGE("read assets failed");
        if (errOut && env->GetArrayLength(errOut) > 0) {
            env->SetObjectArrayElement(errOut, 0, env->NewStringUTF("read assets failed"));
        }
        return 0;
    }
    LOGD("assets: mnn=%zu vocab=%zu", mnn.size(), vocab.size());

    AsrEngine* h = asr_create_from_buffer(mnn.data(), mnn.size(), vocab.data(),
                                          vocab.size(), numThreads);
    if (!h) {
        if (errOut && env->GetArrayLength(errOut) > 0) {
            env->SetObjectArrayElement(errOut, 0, env->NewStringUTF("asr_create_from_buffer failed"));
        }
        return 0;
    }
    return reinterpret_cast<jlong>(h);
}

extern "C" JNIEXPORT jstring JNICALL
Java_com_audio_asr_AsrJni_nativeRecognize(JNIEnv* env, jclass, jlong handle,
                                          jshortArray pcm, jint sampleRate) {
    auto* h = reinterpret_cast<AsrEngine*>(handle);
    if (!h || !pcm) return env->NewStringUTF("");
    const jsize n = env->GetArrayLength(pcm);
    jshort* buf = env->GetShortArrayElements(pcm, nullptr);
    const char* text = asr_recognize_pcm16(h, buf, n, sampleRate);
    env->ReleaseShortArrayElements(pcm, buf, JNI_ABORT);
    if (!text) return env->NewStringUTF("");
    return env->NewStringUTF(text);
}

extern "C" JNIEXPORT jshortArray JNICALL
Java_com_audio_asr_AsrJni_nativeReadWavAsset(JNIEnv* env, jclass, jobject assetManager,
                                             jstring path) {
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    if (!mgr) return nullptr;
    const char* p = env->GetStringUTFChars(path, nullptr);
    std::vector<char> data;
    const bool ok = read_asset(mgr, p, data);
    env->ReleaseStringUTFChars(path, p);
    if (!ok) return nullptr;
    int sr = 0;
    std::vector<short> pcm;
    if (!parse_wav(data, pcm, sr)) return nullptr;
    jshortArray out = env->NewShortArray(static_cast<jsize>(pcm.size()));
    env->SetShortArrayRegion(out, 0, static_cast<jsize>(pcm.size()), pcm.data());
    return out;
}

extern "C" JNIEXPORT void JNICALL
Java_com_audio_asr_AsrJni_nativeDestroy(JNIEnv*, jclass, jlong handle) {
    asr_destroy(reinterpret_cast<AsrEngine*>(handle));
}
