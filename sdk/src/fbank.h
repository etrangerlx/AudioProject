// 80 维 Kaldi 风格 fbank 前端（与训练侧 torchaudio.compliance.kaldi.fbank 对齐）
#pragma once
#include <cstddef>
#include <vector>

namespace asr {

// 特征参数（与 asr_ctc_config.json / asr_dataset.py 一致）
struct FbankOptions {
    int sample_rate = 16000;
    int frame_length_ms = 25;   // 400 采样点
    int frame_shift_ms = 10;    // 160 采样点
    int num_mel_bins = 80;
    float low_freq = 20.0f;
    float high_freq = 0.0f;     // 0 = 采样率/2
    float preemph_coef = 0.97f;
    bool apply_cmvn = true;
};

// 输入 16bit 单声道 PCM，输出 (T, 80) 特征（行优先），返回帧数，失败返回 0
size_t compute_fbank(const short* pcm, size_t num_samples,
                     const FbankOptions& opts, std::vector<float>& feats);

// Kaldi mel 滤波器组（供单元测试/调试）
void build_mel_banks(const FbankOptions& opts, int fft_size,
                     std::vector<float>& weights, int& num_fft_bins);

}  // namespace asr
