#include "fbank.h"

#include <cmath>
#include <cstring>
#include <algorithm>

namespace asr {

namespace {

constexpr float kMelFloor = 1.19209e-07f;  // torch.finfo(float32).eps
constexpr float kCmvnFloor = 1e-5f;

inline float hz_to_mel(float f) { return 1127.0f * std::log(1.0f + f / 700.0f); }

// 预计算 Kaldi mel 三角滤波器
void build_banks(const FbankOptions& opts, int fft_size,
                 std::vector<std::vector<std::pair<int, float>>>& sparse,
                 int& num_fft_bins) {
    const float nyquist = opts.sample_rate / 2.0f;
    const float high = (opts.high_freq > 0.0f && opts.high_freq < nyquist) ? opts.high_freq : nyquist;
    const float fft_bin_width = static_cast<float>(opts.sample_rate) / fft_size;
    num_fft_bins = fft_size / 2 + 1;

    const float mel_low = hz_to_mel(opts.low_freq);
    const float mel_high = hz_to_mel(high);
    const float mel_delta = (mel_high - mel_low) / (opts.num_mel_bins + 1);

    sparse.assign(opts.num_mel_bins, {});
    for (int bin = 0; bin < opts.num_mel_bins; ++bin) {
        const float left = mel_low + bin * mel_delta;
        const float center = mel_low + (bin + 1) * mel_delta;
        const float right = mel_low + (bin + 2) * mel_delta;
        for (int i = 0; i < num_fft_bins; ++i) {
            const float mel = hz_to_mel(fft_bin_width * i);
            if (mel > left && mel < right) {
                float w = (mel < center) ? (mel - left) / (center - left)
                                         : (right - mel) / (right - center);
                if (w != 0.0f) sparse[bin].emplace_back(i, w);
            }
        }
    }
}

// 原地 radix-2 迭代 FFT（double 内部精度，与 torch FFT 对齐）
void fft_radix2(float* re_in, float* im_in, int n) {
    double re[1024], im[1024];
    for (int i = 0; i < n; ++i) { re[i] = re_in[i]; im[i] = im_in[i]; }
    // 位反转
    for (int i = 1, j = 0; i < n; ++i) {
        int bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(re[i], re[j]);
            std::swap(im[i], im[j]);
        }
    }
    for (int len = 2; len <= n; len <<= 1) {
        const double ang = -2.0 * M_PI / len;
        const double wr = std::cos(ang), wi = std::sin(ang);
        for (int i = 0; i < n; i += len) {
            double cr = 1.0, ci = 0.0;
            for (int k = 0; k < len / 2; ++k) {
                const double ur = re[i + k], ui = im[i + k];
                const double vr = re[i + k + len / 2] * cr - im[i + k + len / 2] * ci;
                const double vi = re[i + k + len / 2] * ci + im[i + k + len / 2] * cr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + len / 2] = ur - vr;
                im[i + k + len / 2] = ui - vi;
                const double ncr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = ncr;
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        re_in[i] = static_cast<float>(re[i]);
        im_in[i] = static_cast<float>(im[i]);
    }
}

}  // namespace

void build_mel_banks(const FbankOptions& opts, int fft_size,
                     std::vector<float>& weights, int& num_fft_bins) {
    std::vector<std::vector<std::pair<int, float>>> sparse;
    build_banks(opts, fft_size, sparse, num_fft_bins);
    weights.assign(static_cast<size_t>(opts.num_mel_bins) * num_fft_bins, 0.0f);
    for (int bin = 0; bin < opts.num_mel_bins; ++bin)
        for (auto& [i, w] : sparse[bin])
            weights[static_cast<size_t>(bin) * num_fft_bins + i] = w;
}

size_t compute_fbank(const short* pcm, size_t num_samples,
                     const FbankOptions& opts, std::vector<float>& feats) {
    const int frame_len = opts.sample_rate * opts.frame_length_ms / 1000;   // 400
    const int frame_shift = opts.sample_rate * opts.frame_shift_ms / 1000;  // 160
    // 不足一帧补零，保证至少 1 帧（模型要求 T>=4）
    const size_t min_len = static_cast<size_t>(frame_len);
    const size_t n = num_samples;
    if (n == 0) return 0;
    const long long num_frames = n >= min_len
        ? static_cast<long long>((n - min_len) / frame_shift) + 1
        : 1;

    // 窗口与滤波器
    std::vector<float> window(frame_len);
    for (int i = 0; i < frame_len; ++i) {
        float v = 0.5f - 0.5f * std::cos(2.0f * static_cast<float>(M_PI) * i / (frame_len - 1));
        window[i] = std::pow(v, 0.85f);  // Povey
    }
    int fft_size = 1;
    while (fft_size < frame_len) fft_size <<= 1;  // 512
    std::vector<std::vector<std::pair<int, float>>> sparse;
    int num_fft_bins = 0;
    build_banks(opts, fft_size, sparse, num_fft_bins);

    feats.assign(static_cast<size_t>(num_frames) * opts.num_mel_bins, 0.0f);
    std::vector<float> frame(frame_len);
    std::vector<float> re(fft_size, 0.0f), im(fft_size, 0.0f);
    std::vector<float> power(num_fft_bins);

    for (long long f = 0; f < num_frames; ++f) {
        const size_t start = n >= min_len ? static_cast<size_t>(f) * frame_shift : 0;
        const size_t valid = std::min(static_cast<size_t>(frame_len), n - start);
        // 1) 提帧
        for (size_t i = 0; i < valid; ++i) frame[i] = pcm[start + i] / 32768.0f;
        for (size_t i = valid; i < static_cast<size_t>(frame_len); ++i) frame[i] = 0.0f;
        // 2) 去直流
        float mean = 0.0f;
        for (int i = 0; i < frame_len; ++i) mean += frame[i];
        mean /= frame_len;
        for (int i = 0; i < frame_len; ++i) frame[i] -= mean;
        // 3) 预加重（Kaldi 语义：首样本同样处理）
        for (int i = frame_len - 1; i >= 1; --i) frame[i] -= opts.preemph_coef * frame[i - 1];
        frame[0] -= opts.preemph_coef * frame[0];
        // 4) 加窗
        for (int i = 0; i < frame_len; ++i) frame[i] *= window[i];
        // 5) FFT（右侧补零）
        std::fill(re.begin(), re.end(), 0.0f);
        std::fill(im.begin(), im.end(), 0.0f);
        std::copy(frame.begin(), frame.end(), re.begin());
        fft_radix2(re.data(), im.data(), fft_size);
        // 6) 功率谱（Kaldi 不归一化）
        for (int i = 0; i < num_fft_bins; ++i) power[i] = re[i] * re[i] + im[i] * im[i];
        // 7) mel + log
        for (int bin = 0; bin < opts.num_mel_bins; ++bin) {
            float e = 0.0f;
            for (auto& [i, w] : sparse[bin]) e += w * power[i];
            feats[static_cast<size_t>(f) * opts.num_mel_bins + bin] =
                std::log(std::max(e, kMelFloor));
        }
    }

    // 8) 语句级 CMVN（无偏 std，分母 n-1；单帧跳过，与 asr_dataset.py 一致）
    if (opts.apply_cmvn && num_frames > 1) {
        const double nf = static_cast<double>(num_frames);
        for (int bin = 0; bin < opts.num_mel_bins; ++bin) {
            double sum = 0.0, sum2 = 0.0;
            for (long long f = 0; f < num_frames; ++f) {
                const double v = feats[static_cast<size_t>(f) * opts.num_mel_bins + bin];
                sum += v;
                sum2 += v * v;
            }
            const double mean = sum / nf;
            const double var = std::max((sum2 - nf * mean * mean) / (nf - 1.0), 0.0);
            const double scale = 1.0 / std::max(std::sqrt(var), static_cast<double>(kCmvnFloor));
            for (long long f = 0; f < num_frames; ++f) {
                float& v = feats[static_cast<size_t>(f) * opts.num_mel_bins + bin];
                v = static_cast<float>((v - mean) * scale);
            }
        }
    }
    return static_cast<size_t>(num_frames);
}

}  // namespace asr
