// JNI 桥接：silero-vad 流式静音检测（MNN 推理）
// 模型为静态内联版 silero_vad.mnn（16k 分支已固化，输入 input[1,576]/state[2,1,128]）
// 流式协议：512 样点 + 64 样点 context，stateN 输出回填为下一块 state 输入
#include <jni.h>
#include <android/asset_manager.h>
#include <android/asset_manager_jni.h>
#include <android/log.h>

#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>

#define LOG_TAG "vad_jni"
#define LOGD(...) __android_log_print(ANDROID_LOG_DEBUG, LOG_TAG, __VA_ARGS__)
#define LOGE(...) __android_log_print(ANDROID_LOG_ERROR, LOG_TAG, __VA_ARGS__)

namespace {

constexpr int kChunk = 512;   // 32ms @16k
constexpr int kCtx = 64;      // 历史样点数
constexpr int kStateSize = 2 * 1 * 128;

struct VadEngine {
    std::unique_ptr<MNN::Interpreter> interp;
    MNN::Session* session = nullptr;
    MNN::Tensor* inputT = nullptr;
    MNN::Tensor* stateT = nullptr;
    MNN::Tensor* outputT = nullptr;
    MNN::Tensor* stateNT = nullptr;

    std::vector<float> pending;   // 不足一块的剩余样点
    std::vector<float> context;   // 最近 64 个已处理样点
    std::vector<float> state;     // LSTM 状态
    float lastProb = 0.f;

    VadEngine() : pending(), context(kCtx, 0.f), state(kStateSize, 0.f) {}
};

bool read_asset(AAssetManager* mgr, const char* path, std::vector<char>& out) {
    AAsset* asset = AAssetManager_open(mgr, path, AASSET_MODE_BUFFER);
    if (!asset) return false;
    const off_t len = AAsset_getLength(asset);
    out.resize(static_cast<size_t>(len));
    const int got = AAsset_read(asset, out.data(), static_cast<size_t>(len));
    AAsset_close(asset);
    return got == static_cast<int>(len);
}

}  // namespace

extern "C" JNIEXPORT jlong JNICALL
Java_com_audio_asr_VadJni_nativeVadCreate(JNIEnv* env, jclass, jobject assetManager) {
    AAssetManager* mgr = AAssetManager_fromJava(env, assetManager);
    if (!mgr) return 0;
    std::vector<char> mnn;
    if (!read_asset(mgr, "silero_vad.mnn", mnn)) {
        LOGE("read silero_vad.mnn failed");
        return 0;
    }
    LOGD("silero_vad.mnn size=%zu", mnn.size());

    auto* h = new VadEngine();
    h->interp = std::unique_ptr<MNN::Interpreter>(MNN::Interpreter::createFromBuffer(
            mnn.data(), mnn.size()));
    if (!h->interp) { delete h; return 0; }
    MNN::ScheduleConfig cfg;
    cfg.numThread = 1;
    h->session = h->interp->createSession(cfg);
    if (!h->session) { delete h; return 0; }
    h->inputT = h->interp->getSessionInput(h->session, "input");
    h->stateT = h->interp->getSessionInput(h->session, "state");
    h->outputT = h->interp->getSessionOutput(h->session, "output");
    h->stateNT = h->interp->getSessionOutput(h->session, "stateN");
    return reinterpret_cast<jlong>(h);
}

// 喂入一段 16-bit PCM（如 100ms=1600 点），内部按 512 点切块流式推理
// 返回最近一块的语音概率 [0,1]
extern "C" JNIEXPORT jfloat JNICALL
Java_com_audio_asr_VadJni_nativeVadProcess(JNIEnv* env, jclass, jlong handle,
                                           jshortArray pcm, jint offset, jint len) {
    auto* h = reinterpret_cast<VadEngine*>(handle);
    if (!h || !pcm || len <= 0) return -1.f;
    jshort* s = env->GetShortArrayElements(pcm, nullptr);
    if (!s) return -1.f;

    const jshort* begin = s + offset;
    h->pending.reserve(h->pending.size() + static_cast<size_t>(len));
    for (jint i = 0; i < len; ++i) h->pending.push_back(static_cast<float>(begin[i]) / 32768.f);
    env->ReleaseShortArrayElements(pcm, s, JNI_ABORT);

    while (h->pending.size() >= kChunk) {
        // 输入 = 64 点 context + 512 点当前块
        MNN::Tensor in_host(h->inputT, h->inputT->getDimensionType());
        float* ih = in_host.host<float>();
        memcpy(ih, h->context.data(), kCtx * sizeof(float));
        memcpy(ih + kCtx, h->pending.data(), kChunk * sizeof(float));
        h->inputT->copyFromHostTensor(&in_host);

        MNN::Tensor st_host(h->stateT, h->stateT->getDimensionType());
        memcpy(st_host.host<float>(), h->state.data(), kStateSize * sizeof(float));
        h->stateT->copyFromHostTensor(&st_host);

        if (h->interp->runSession(h->session) != MNN::NO_ERROR) {
            LOGE("runSession failed");
            return -1.f;
        }

        MNN::Tensor out_host(h->outputT, h->outputT->getDimensionType());
        h->outputT->copyToHostTensor(&out_host);
        h->lastProb = out_host.host<float>()[0];

        MNN::Tensor stn_host(h->stateNT, h->stateNT->getDimensionType());
        h->stateNT->copyToHostTensor(&stn_host);
        memcpy(h->state.data(), stn_host.host<float>(), kStateSize * sizeof(float));

        memcpy(h->context.data(), h->pending.data(), kCtx * sizeof(float));
        h->pending.erase(h->pending.begin(), h->pending.begin() + kChunk);
    }
    return h->lastProb;
}

extern "C" JNIEXPORT void JNICALL
Java_com_audio_asr_VadJni_nativeVadDestroy(JNIEnv*, jclass, jlong handle) {
    auto* h = reinterpret_cast<VadEngine*>(handle);
    if (!h) return;
    if (h->session) h->interp->releaseSession(h->session);
    delete h;
}
