// SpeexDSP Android 接口验证程序
// 用途: 验证 SpeexDSP 能否交叉编译进 Android 并调用其语音信号处理接口
// 测试内容:
//   1. speex_preprocess 降噪: 合成 16kHz 纯白噪声，验证处理后能量下降
//   2. speex_resampler 重采样: 16k -> 8k 长度正确性
//   3. speex_echo (AEC) 基本调用不崩溃
// 编译: 由 verify_speexdsp_android 流程用 NDK clang 交叉编译
// 运行: 真机 /data/local/tmp 或模拟器
#include <speex/speex_preprocess.h>
#include <speex/speex_resampler.h>
#include <speex/speex_echo.h>
#include <speex/speexdsp_types.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {

const int kSampleRate = 16000;
const int kFrameSize = 320;   // 20ms
const int kNumFrames = 100;   // 2 秒

// 简单线性同余伪随机，避免依赖 rand 的跨平台差异
struct Rng {
    unsigned s = 12345u;
    double uniform() { s = s * 1103515245u + 12345u; return (s >> 8) / double(1u << 24) - 1.0; }
};

double rms(const short* x, int n) {
    double s = 0;
    for (int i = 0; i < n; ++i) s += double(x[i]) * x[i];
    return std::sqrt(s / n);
}

int test_preprocess_denoise() {
    printf("[test1] speex_preprocess 降噪 (16bit 纯噪声输入)...\n");
    SpeexPreprocessState* st = speex_preprocess_state_init(kFrameSize, kSampleRate);
    if (!st) { printf("  FAIL: state_init 失败\n"); return 1; }
    int denoise = 30;
    speex_preprocess_ctl(st, SPEEX_PREPROCESS_SET_DENOISE, &denoise);

    Rng rng;
    std::vector<short> frame(kFrameSize);
    double ein = 0, eout = 0;
    for (int f = 0; f < kNumFrames; ++f) {
        for (int i = 0; i < kFrameSize; ++i)
            frame[i] = short(0.2 * rng.uniform() * 32767.0);
        ein += rms(frame.data(), kFrameSize);
        speex_preprocess_run(st, frame.data());
        eout += rms(frame.data(), kFrameSize);
    }
    const double ein_avg = ein / kNumFrames, eout_avg = eout / kNumFrames;
    printf("  纯噪声 RMS: 输入 %.1f -> 输出 %.1f (降低 %.1f%%)\n",
           ein_avg, eout_avg, (1.0 - eout_avg / ein_avg) * 100.0);
    speex_preprocess_state_destroy(st);
    if (eout_avg < ein_avg) { printf("  PASS\n"); return 0; }
    printf("  FAIL: 降噪后能量未下降\n");
    return 1;
}

int test_resampler() {
    printf("[test2] speex_resampler 16k->8k...\n");
    int err = 0;
    SpeexResamplerState* rs = speex_resampler_init(1, kSampleRate, kSampleRate / 2, 3, &err);
    if (err || !rs) { printf("  FAIL: init err=%d\n", err); return 1; }
    const int in_len = kSampleRate;           // 1s
    const int out_len = kSampleRate / 2;      // 0.5s
    std::vector<float> in(in_len), out(out_len + 1);
    for (int i = 0; i < in_len; ++i) in[i] = float(0.5 * std::sin(2 * M_PI * 100.0 * i / kSampleRate));
    spx_uint32_t ilen = in_len, olen = out_len + 1;
    const int rerr = speex_resampler_process_float(rs, 0, in.data(), &ilen, out.data(), &olen);
    printf("  err=%d 输出样本数 %u (期望 %u)\n", rerr, olen, out_len);
    speex_resampler_destroy(rs);
    if (rerr == 0 && olen == out_len) { printf("  PASS\n"); return 0; }
    printf("  FAIL\n");
    return 1;
}

int test_echo_aec() {
    printf("[test3] speex_echo AEC 基本调用...\n");
    SpeexEchoState* ec = speex_echo_state_init(kFrameSize, 20); // 200ms 回声尾长
    std::vector<short> far(kFrameSize), near(kFrameSize), out(kFrameSize);
    for (int f = 0; f < 50; ++f) {
        for (int i = 0; i < kFrameSize; ++i) {
            const double t = (f * kFrameSize + i) / double(kSampleRate);
            far[i] = short(0.3 * std::sin(2 * M_PI * 300.0 * t) * 32767.0);
            near[i] = short(0.1 * double(far[i])); // 简单近端
        }
        speex_echo_state_reset(ec);
        speex_echo_cancellation(ec, near.data(), far.data(), out.data());
    }
    speex_echo_state_destroy(ec);
    printf("  PASS (未崩溃, 接口可用)\n");
    return 0;
}

} // namespace

int main() {
    printf("SpeexDSP android 接口验证开始\n");
    int fails = 0;
    fails += test_preprocess_denoise();
    fails += test_resampler();
    fails += test_echo_aec();
    printf(fails == 0 ? "ALL PASS\n" : "SOME TEST FAILED\n");
    return fails;
}