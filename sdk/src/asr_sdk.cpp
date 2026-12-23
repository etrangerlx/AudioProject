#include "asr_sdk.h"

#include "fbank.h"

#include <MNN/Interpreter.hpp>
#include <MNN/MNNForwardType.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {

constexpr int kBlankId = 0;
constexpr int kTargetSampleRate = 16000;
constexpr int kVocabSize = 3317;  // 仅用于校验，实际以词表行数为准

struct Vocab {
    std::vector<std::string> tokens;
};

bool load_vocab_text(const char* data, size_t len, Vocab& vocab) {
    vocab.tokens.clear();
    std::string text(data, len);
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        std::string line = text.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!line.empty()) vocab.tokens.push_back(line);
        if (eol == text.size()) break;
        pos = eol + 1;
    }
    return !vocab.tokens.empty() && vocab.tokens[0] == "<blk>";
}

bool load_vocab_file(const char* path, Vocab& vocab) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    fseek(f, 0, SEEK_END);
    long size = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> buf(static_cast<size_t>(size));
    size_t got = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    if (got != buf.size()) return false;
    return load_vocab_text(buf.data(), buf.size(), vocab);
}

// 线性重采样（与 numpy.interp 一致）
std::vector<short> resample(const short* in, int n_in, int sr_in) {
    if (sr_in == kTargetSampleRate || n_in <= 0) return std::vector<short>(in, in + n_in);
    const int n_out = static_cast<int>(std::llround(
        static_cast<double>(n_in) * kTargetSampleRate / sr_in));
    std::vector<short> out(n_out);
    if (n_out <= 1) {
        out[0] = in[0];
        return out;
    }
    const double ratio = static_cast<double>(n_in - 1) / (n_out - 1);
    for (int i = 0; i < n_out; ++i) {
        const double pos = i * ratio;
        const int i0 = static_cast<int>(pos);
        const int i1 = std::min(i0 + 1, n_in - 1);
        const double frac = pos - i0;
        const double v = in[i0] + (in[i1] - in[i0]) * frac;
        out[i] = static_cast<short>(std::lround(v));
    }
    return out;
}

// CTC 贪心解码：argmax -> 去重去 blank -> 拼 UTF-8
std::string ctc_greedy(const float* log_probs, int num_frames, int vocab_size,
                       const Vocab& vocab) {
    std::string text;
    int prev = -1;
    for (int t = 0; t < num_frames; ++t) {
        const float* row = log_probs + static_cast<size_t>(t) * vocab_size;
        int best = 0;
        float bv = row[0];
        for (int c = 1; c < vocab_size; ++c) {
            if (row[c] > bv) { bv = row[c]; best = c; }
        }
        if (best != kBlankId && best != prev && best < static_cast<int>(vocab.tokens.size())) {
            text += vocab.tokens[best];
        }
        prev = best;
    }
    return text;
}

}  // namespace

struct AsrEngine {
    std::unique_ptr<MNN::Interpreter> interp;
    MNN::Session* session = nullptr;
    Vocab vocab;
    int num_threads = 4;
    std::string error;
    std::vector<char> last_text;  // asr_recognize 返回文本的存储
    // 模型/词表的持久内存（buffer 模式）
    std::vector<char> mnn_buf;
    std::string vocab_buf;

    void set_error(const std::string& e) { error = e; }
};

AsrEngine* asr_create_impl(std::unique_ptr<MNN::Interpreter> interp,
                           Vocab vocab, int num_threads) {
    auto* h = new AsrEngine();
    h->interp.reset(interp.release());
    h->vocab = std::move(vocab);
    h->num_threads = num_threads > 0 ? num_threads : 4;
    MNN::ScheduleConfig config;
    config.type = MNN_FORWARD_CPU;
    config.numThread = h->num_threads;
    MNN::BackendConfig backend;
    backend.precision = MNN::BackendConfig::Precision_High;
    backend.memory = MNN::BackendConfig::Memory_High;
    config.backendConfig = &backend;
    h->session = h->interp->createSession(config);
    if (!h->session) {
        h->set_error("createSession failed");
        delete h;
        return nullptr;
    }
    return h;
}

AsrEngine* asr_create(const char* mnnPath, const char* vocabPath, int numThreads) {
    if (!mnnPath || !vocabPath) return nullptr;
    auto interp = std::unique_ptr<MNN::Interpreter>(MNN::Interpreter::createFromFile(mnnPath));
    if (!interp) return nullptr;
    Vocab vocab;
    if (!load_vocab_file(vocabPath, vocab)) return nullptr;
    return asr_create_impl(std::move(interp), std::move(vocab), numThreads);
}

AsrEngine* asr_create_from_buffer(const void* mnnBuf, size_t mnnSize,
                                  const char* vocabData, size_t vocabLen,
                                  int numThreads) {
    if (!mnnBuf || mnnSize == 0 || !vocabData || vocabLen == 0) return nullptr;
    auto interp = std::unique_ptr<MNN::Interpreter>(
        MNN::Interpreter::createFromBuffer(mnnBuf, mnnSize));
    if (!interp) return nullptr;
    Vocab vocab;
    if (!load_vocab_text(vocabData, vocabLen, vocab)) return nullptr;
    auto* h = asr_create_impl(std::move(interp), std::move(vocab), numThreads);
    if (h) {  // MNN createFromBuffer 不持有 buffer，需要保活
        h->mnn_buf.assign(static_cast<const char*>(mnnBuf),
                          static_cast<const char*>(mnnBuf) + mnnSize);
        h->vocab_buf.assign(vocabData, vocabLen);
    }
    return h;
}

const char* asr_recognize_pcm16(AsrEngine* h, const short* pcm, int numSamples,
                                int sampleRate) {
    if (!h || !pcm || numSamples <= 0) {
        if (h) h->set_error("invalid args");
        return nullptr;
    }
    // 1) 重采样到 16k
    const std::vector<short> resampled =
        resample(pcm, numSamples, sampleRate > 0 ? sampleRate : kTargetSampleRate);

    // 2) fbank
    asr::FbankOptions opts;
    std::vector<float> feats;
    const size_t num_frames = asr::compute_fbank(resampled.data(),
                                                 static_cast<int>(resampled.size()),
                                                 opts, feats);
    if (num_frames < 4) {
        h->set_error("audio too short");
        return nullptr;
    }

    // 3) MNN 推理
    MNN::Tensor* input = h->interp->getSessionInput(h->session, "fbank");
    MNN::Tensor* lens = h->interp->getSessionInput(h->session, "input_lengths");
    h->interp->resizeTensor(input, {1, static_cast<int>(num_frames), 80});
    h->interp->resizeTensor(lens, {1});
    h->interp->resizeSession(h->session);

    {
        MNN::Tensor in_host(input, input->getDimensionType());
        if (in_host.elementSize() != static_cast<int>(feats.size())) {
            h->set_error("unexpected input size");
            return nullptr;
        }
        memcpy(in_host.host<float>(), feats.data(), feats.size() * sizeof(float));
        input->copyFromHostTensor(&in_host);

        MNN::Tensor lens_host(lens, lens->getDimensionType());
        lens_host.host<int64_t>()[0] = static_cast<int64_t>(num_frames);
        lens->copyFromHostTensor(&lens_host);
    }

    if (h->interp->runSession(h->session) != MNN::NO_ERROR) {
        h->set_error("runSession failed");
        return nullptr;
    }

    MNN::Tensor* out = h->interp->getSessionOutput(h->session, "log_probs");
    MNN::Tensor out_host(out, out->getDimensionType());
    out->copyToHostTensor(&out_host);
    const auto out_shape = out_host.shape();  // {1, T2, vocab}
    const int t2 = out_shape.size() >= 2 ? out_shape[1] : 0;
    const int vocab = out_shape.size() >= 3 ? out_shape[2] : static_cast<int>(h->vocab.tokens.size());

    MNN::Tensor* out_lens = h->interp->getSessionOutput(h->session, "output_lengths");
    MNN::Tensor lens_out_host(out_lens, out_lens->getDimensionType());
    out_lens->copyToHostTensor(&lens_out_host);
    int valid_t = t2;
    if (out_shape.size() >= 1 && out_host.elementSize() >= 1) {
        const int64_t l = lens_out_host.host<int64_t>()[0];
        if (l > 0 && l < valid_t) valid_t = static_cast<int>(l);
    }

    // 4) CTC 贪心解码
    h->last_text.clear();
    const std::string text = ctc_greedy(out_host.host<float>(), valid_t, vocab, h->vocab);
    h->last_text.assign(text.begin(), text.end());
    h->last_text.push_back('\0');
    return h->last_text.data();
}

void asr_free_text(const char* text) { (void)text; /* 文本由引擎持有，无需释放 */ }

const char* asr_last_error(AsrEngine* h) {
    return h ? h->error.c_str() : "null engine";
}

int asr_debug_fbank(AsrEngine* h, const short* pcm, int numSamples,
                    int sampleRate, float** outFeats) {
    if (!h || !pcm || numSamples <= 0 || !outFeats) return 0;
    const std::vector<short> resampled = resample(pcm, numSamples, sampleRate);
    asr::FbankOptions opts;
    std::vector<float> feats;
        const size_t num_frames =
            asr::compute_fbank(resampled.data(), static_cast<int>(resampled.size()), opts, feats);
    if (num_frames == 0) return 0;
    *outFeats = static_cast<float*>(malloc(feats.size() * sizeof(float)));
    memcpy(*outFeats, feats.data(), feats.size() * sizeof(float));
    return static_cast<int>(num_frames);
}

int asr_debug_logits(AsrEngine* h, const short* pcm, int numSamples,
                     int sampleRate, float** outFrames, int* outVocab) {
    if (!h || !pcm || numSamples <= 0 || !outFrames || !outVocab) return 0;
    const std::vector<short> resampled = resample(pcm, numSamples, sampleRate);
    asr::FbankOptions opts;
    std::vector<float> feats;
    const size_t num_frames =
        asr::compute_fbank(resampled.data(), static_cast<int>(resampled.size()), opts, feats);
    if (num_frames < 4) return 0;

    MNN::Tensor* input = h->interp->getSessionInput(h->session, "fbank");
    MNN::Tensor* lens = h->interp->getSessionInput(h->session, "input_lengths");
    h->interp->resizeTensor(input, {1, static_cast<int>(num_frames), 80});
    h->interp->resizeTensor(lens, {1});
    h->interp->resizeSession(h->session);
    {
        MNN::Tensor in_host(input, input->getDimensionType());
        memcpy(in_host.host<float>(), feats.data(), feats.size() * sizeof(float));
        input->copyFromHostTensor(&in_host);
        MNN::Tensor lens_host(lens, lens->getDimensionType());
        lens_host.host<int64_t>()[0] = static_cast<int64_t>(num_frames);
        lens->copyFromHostTensor(&lens_host);
    }
    if (h->interp->runSession(h->session) != MNN::NO_ERROR) return 0;
    MNN::Tensor* out = h->interp->getSessionOutput(h->session, "log_probs");
    MNN::Tensor out_host(out, out->getDimensionType());
    out->copyToHostTensor(&out_host);
    const auto shape = out_host.shape();
    if (shape.size() < 3) return 0;
    const int t2 = shape[1], vocab = shape[2];
    *outVocab = vocab;
    *outFrames = static_cast<float*>(malloc(static_cast<size_t>(t2) * vocab * sizeof(float)));
    memcpy(*outFrames, out_host.host<float>(), static_cast<size_t>(t2) * vocab * sizeof(float));
    return t2;
}

void asr_destroy(AsrEngine* h) {
    if (!h) return;
    if (h->session) h->interp->releaseSession(h->session);
    delete h;
}
