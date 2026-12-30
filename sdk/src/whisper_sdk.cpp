#include "whisper_sdk.h"

#include <MNN/Interpreter.hpp>
#include <MNN/MNNForwardType.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

constexpr int kSampleRate = 16000;
constexpr int kNMels = 80;
constexpr int kNFFT = 400;
constexpr int kHop = 160;
constexpr int kNBins = kNFFT / 2 + 1;   // 201
constexpr int kMaxFrames = 3000;        // 30s @ 16k / 160
constexpr int kNSamples = 480000;
constexpr int kEncLen = 1500;
constexpr int kLayers = 4;
constexpr int kHeads = 6;
constexpr int kHeadDim = 64;
constexpr int kDim = 384;
constexpr int kVocab = 51865;
constexpr int kMaxTarget = 448;
constexpr int kSOT = 50258;
constexpr int kEOT = 50257;
constexpr int kNoTimestamps = 50363;
constexpr float kNegInf = -1e9f;

// config.json suppress_tokens
const int kSuppressTokens[] = {
    1, 2, 7, 8, 9, 10, 14, 25, 26, 27, 28, 29, 31, 58, 59, 60, 61, 62, 63,
    90, 91, 92, 93, 359, 503, 522, 542, 873, 893, 902, 918, 922, 931, 1350,
    1853, 1982, 2460, 2627, 3246, 3253, 3268, 3536, 3846, 3961, 4183, 4667,
    6585, 6647, 7273, 9061, 9383, 10428, 10929, 11938, 12033, 12331, 12562,
    13793, 14157, 14635, 15265, 15618, 16553, 16604, 18362, 18956, 20075,
    21675, 22520, 26130, 26161, 26435, 28279, 29464, 31650, 32302, 32470,
    36865, 42863, 47425, 49870, 50254, 50258, 50358, 50359, 50360, 50361, 50362
};

std::vector<char> read_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return {};
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> buf(static_cast<size_t>(n));
    size_t got = fread(buf.data(), 1, buf.size(), f);
    fclose(f);
    if (got != buf.size()) return {};
    return buf;
}

std::vector<short> resample(const short* in, int n_in, int sr_in) {
    if (sr_in == kSampleRate || n_in <= 0) return std::vector<short>(in, in + n_in);
    const int n_out = static_cast<int>(std::llround(
        static_cast<double>(n_in) * kSampleRate / sr_in));
    std::vector<short> out(n_out);
    if (n_out <= 1) { out[0] = in[0]; return out; }
    const double ratio = static_cast<double>(n_in - 1) / (n_out - 1);
    for (int i = 0; i < n_out; ++i) {
        const double pos = i * ratio;
        const int i0 = static_cast<int>(pos);
        const int i1 = std::min(i0 + 1, n_in - 1);
        out[i] = static_cast<short>(std::lround(in[i0] + (in[i1] - in[i0]) * (pos - i0)));
    }
    return out;
}

// GPT-2 / Whisper byte-level BPE reverse map: unicode codepoint -> raw byte
void build_byte_unmap(std::unordered_map<uint32_t, unsigned char>& unmap) {
    std::vector<int> bs;
    for (int c = '!'; c <= '~'; ++c) bs.push_back(c);
    for (int c = 0xA1; c <= 0xAC; ++c) bs.push_back(c);
    for (int c = 0xAE; c <= 0xFF; ++c) bs.push_back(c);
    std::vector<int> cs = bs;
    int n = 0;
    for (int b = 0; b < 256; ++b) {
        if (std::find(bs.begin(), bs.end(), b) == bs.end()) {
            bs.push_back(b);
            cs.push_back(256 + n++);
        }
    }
    for (int i = 0; i < 256; ++i) unmap[static_cast<uint32_t>(cs[i])] = static_cast<unsigned char>(bs[i]);
}

std::vector<std::string> load_vocab(const char* data, size_t len) {
    std::vector<std::string> tokens;
    std::string text(data, len);
    size_t pos = 0;
    while (pos <= text.size()) {
        size_t eol = text.find('\n', pos);
        if (eol == std::string::npos) eol = text.size();
        std::string line = text.substr(pos, eol - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        tokens.push_back(line);
        if (eol == text.size()) break;
        pos = eol + 1;
    }
    return tokens;
}

uint32_t next_utf8_cp(const std::string& s, size_t& pos) {
    unsigned char c = static_cast<unsigned char>(s[pos++]);
    if (c < 0x80) return c;
    int extra = 0;
    uint32_t cp = 0;
    if ((c & 0xE0) == 0xC0) { cp = c & 0x1F; extra = 1; }
    else if ((c & 0xF0) == 0xE0) { cp = c & 0x0F; extra = 2; }
    else if ((c & 0xF8) == 0xF0) { cp = c & 0x07; extra = 3; }
    else return c;
    for (int i = 0; i < extra && pos < s.size(); ++i) {
        cp = (cp << 6) | (static_cast<unsigned char>(s[pos++]) & 0x3F);
    }
    return cp;
}

std::string decode_tokens(const std::vector<int>& ids,
                          const std::vector<std::string>& vocab,
                          const std::unordered_map<uint32_t, unsigned char>& unmap) {
    std::string out;
    for (int id : ids) {
        if (id < 0 || id >= static_cast<int>(vocab.size())) continue;
        if (id >= 50257) continue;  // special tokens
        const std::string& tok = vocab[id];
        size_t pos = 0;
        while (pos < tok.size()) {
            uint32_t cp = next_utf8_cp(tok, pos);
            auto it = unmap.find(cp);
            if (it != unmap.end()) out.push_back(static_cast<char>(it->second));
        }
    }
    return out;
}

// Compute Whisper log-mel [80,3000] matching torchaudio / HF WhisperFeatureExtractor
std::vector<float> compute_mel(const std::vector<short>& pcm, const float* mel_filters) {
    std::vector<float> wave(kNSamples, 0.0f);
    const int n = std::min(kNSamples, static_cast<int>(pcm.size()));
    for (int i = 0; i < n; ++i) wave[i] = pcm[i] / 32768.0f;

    // reflect pad (center=True, pad = n_fft/2 = 200)
    const int pad = kNFFT / 2;
    std::vector<float> padded(kNSamples + 2 * pad);
    for (int i = 0; i < pad; ++i) padded[i] = wave[pad - i];
    memcpy(padded.data() + pad, wave.data(), kNSamples * sizeof(float));
    for (int i = 0; i < pad; ++i) padded[pad + kNSamples + i] = wave[kNSamples - 2 - i];

    float win[kNFFT];
    for (int i = 0; i < kNFFT; ++i) {
        win[i] = 0.5f - 0.5f * static_cast<float>(cos(2.0 * M_PI * i / kNFFT));
    }
    float twiddle[kNFFT][kNBins];
    for (int i = 0; i < kNFFT; ++i) {
        for (int k = 0; k < kNBins; ++k) {
            twiddle[i][k] = static_cast<float>(2.0 * M_PI * k * i / kNFFT);
        }
    }

    std::vector<float> mel(kNMels * kMaxFrames, 0.0f);
    float mag2[kNBins];
    for (int t = 0; t < kMaxFrames; ++t) {
        const float* frame = padded.data() + t * kHop;
        for (int k = 0; k < kNBins; ++k) {
            float re = 0.0f, im = 0.0f;
            for (int i = 0; i < kNFFT; ++i) {
                const float v = frame[i] * win[i];
                const float ang = twiddle[i][k];
                re += v * cosf(ang);
                im -= v * sinf(ang);
            }
            mag2[k] = re * re + im * im;
        }
        for (int m = 0; m < kNMels; ++m) {
            const float* f = mel_filters + m * kNBins;
            float s = 0.0f;
            for (int k = 0; k < kNBins; ++k) s += f[k] * mag2[k];
            mel[static_cast<size_t>(m) * kMaxFrames + t] = s;  // [80,3000] mel-major
        }
    }
    float max_log = -1e30f;
    for (float& v : mel) {
        v = log10f(std::max(v, 1e-10f));
        if (v > max_log) max_log = v;
    }
    const float floor_log = max_log - 8.0f;
    for (float& v : mel) v = (std::max(v, floor_log) + 4.0f) / 4.0f;
    return mel;
}

MNN::ScheduleConfig cpu_config(int num_threads) {
    MNN::ScheduleConfig config;
    config.type = MNN_FORWARD_CPU;
    config.numThread = num_threads;
    MNN::BackendConfig backend;
    backend.precision = MNN::BackendConfig::Precision_High;
    backend.memory = MNN::BackendConfig::Memory_High;
    config.backendConfig = &backend;
    return config;
}

}  // namespace

struct WhisperEngine {
    std::unique_ptr<MNN::Interpreter> enc_interp, dec_interp;
    MNN::Session* enc_session = nullptr;
    MNN::Session* dec_session = nullptr;
    std::vector<float> mel_filters, pos_emb;
    std::vector<std::string> vocab;
    std::unordered_map<uint32_t, unsigned char> byte_unmap;
    std::vector<char> suppressed;
    int num_threads = 4;
    std::string error, last_text;
    // keep buffers alive for createFromBuffer
    std::vector<char> enc_buf, dec_buf, mel_buf, pos_buf, vocab_buf;

    void set_error(const std::string& e) { error = e; }

    MNN::Tensor* io_tensor(MNN::Session* s, const char* name, bool input) {
        return input ? enc_interp->getSessionInput(s, name) : enc_interp->getSessionOutput(s, name);
    }

    bool run_encoder(const std::vector<float>& mel,
                     std::vector<float>& cross_k, std::vector<float>& cross_v) {
        MNN::Tensor* in = enc_interp->getSessionInput(enc_session, "mel");
        enc_interp->resizeTensor(in, {1, kNMels, kMaxFrames});
        enc_interp->resizeSession(enc_session);
        MNN::Tensor in_host(in, in->getDimensionType());
        memcpy(in_host.host<float>(), mel.data(), mel.size() * sizeof(float));
        in->copyFromHostTensor(&in_host);
        if (enc_interp->runSession(enc_session) != MNN::NO_ERROR) {
            set_error("whisper encoder runSession failed");
            return false;
        }
        auto copy_out = [&](const char* name, std::vector<float>& dst) {
            MNN::Tensor* t = enc_interp->getSessionOutput(enc_session, name);
            MNN::Tensor th(t, t->getDimensionType());
            t->copyToHostTensor(&th);
            const float* p = th.host<float>();
            dst.assign(p, p + th.elementSize());
        };
        copy_out("cross_k", cross_k);
        copy_out("cross_v", cross_v);
        const size_t expect = static_cast<size_t>(kLayers) * kHeads * kEncLen * kHeadDim;
        if (cross_k.size() != expect || cross_v.size() != expect) {
            set_error("unexpected cross_k/v size");
            return false;
        }
        return true;
    }

    // Static-shape decoder: cache has kMaxTarget slots; mask selects valid history + new token.
    bool run_decoder(int token, int valid,
                     const std::vector<float>& cross_k, const std::vector<float>& cross_v,
                     std::vector<float>& self_k, std::vector<float>& self_v,
                     std::vector<float>& logits) {
        auto set_tensor = [&](const char* name, const std::vector<int>& dims,
                              const float* src, size_t count) {
            MNN::Tensor* t = dec_interp->getSessionInput(dec_session, name);
            dec_interp->resizeTensor(t, dims);
            MNN::Tensor th(t, t->getDimensionType());
            if (src && count) memcpy(th.host<float>(), src, count * sizeof(float));
            t->copyFromHostTensor(&th);
        };
        std::vector<float> mask(static_cast<size_t>(kMaxTarget + 1), kNegInf);
        for (int i = 0; i < valid; ++i) mask[i] = 0.0f;
        mask[kMaxTarget] = 0.0f;  // newly computed current token

        MNN::Tensor* tok = dec_interp->getSessionInput(dec_session, "tokens");
        dec_interp->resizeTensor(tok, {1, 1});
        MNN::Tensor tok_h(tok, tok->getDimensionType());
        tok_h.host<int64_t>()[0] = token;
        tok->copyFromHostTensor(&tok_h);

        set_tensor("self_k", {kLayers, 1, kHeads, kMaxTarget, kHeadDim}, self_k.data(), self_k.size());
        set_tensor("self_v", {kLayers, 1, kHeads, kMaxTarget, kHeadDim}, self_v.data(), self_v.size());
        set_tensor("cross_k", {kLayers, 1, kHeads, kEncLen, kHeadDim}, cross_k.data(), cross_k.size());
        set_tensor("cross_v", {kLayers, 1, kHeads, kEncLen, kHeadDim}, cross_v.data(), cross_v.size());
        set_tensor("attn_mask", {1, 1, 1, kMaxTarget + 1}, mask.data(), mask.size());
        set_tensor("pos_emb", {1, 1, kDim},
                   pos_emb.data() + static_cast<size_t>(valid) * kDim, kDim);
        dec_interp->resizeSession(dec_session);
        if (dec_interp->runSession(dec_session) != MNN::NO_ERROR) {
            set_error("whisper decoder runSession failed");
            return false;
        }
        auto copy_out = [&](const char* name, std::vector<float>& dst) {
            MNN::Tensor* t = dec_interp->getSessionOutput(dec_session, name);
            MNN::Tensor th(t, t->getDimensionType());
            t->copyToHostTensor(&th);
            const float* p = th.host<float>();
            dst.assign(p, p + th.elementSize());
        };
        std::vector<float> new_k, new_v;
        copy_out("logits", logits);
        copy_out("self_k_new", new_k);
        copy_out("self_v_new", new_v);
        const size_t expect = static_cast<size_t>(kLayers) * kHeads * (kMaxTarget + 1) * kHeadDim;
        if (new_k.size() != expect || new_v.size() != expect) {
            set_error("unexpected self_k_new size");
            return false;
        }
        // write newly computed K/V (last slot) into cache[valid]
        for (int l = 0; l < kLayers; ++l) {
            for (int h = 0; h < kHeads; ++h) {
                const size_t src = ((static_cast<size_t>(l) * kHeads + h) * (kMaxTarget + 1) + kMaxTarget) * kHeadDim;
                const size_t dst = (static_cast<size_t>(l) * kHeads + h) * kMaxTarget * kHeadDim
                                   + static_cast<size_t>(valid) * kHeadDim;
                memcpy(self_k.data() + dst, new_k.data() + src, kHeadDim * sizeof(float));
                memcpy(self_v.data() + dst, new_v.data() + src, kHeadDim * sizeof(float));
            }
        }
        if (logits.size() != kVocab) {
            set_error("unexpected logits size");
            return false;
        }
        return true;
    }
};

WhisperEngine* whisper_create_from_buffers(const WhisperBuffers* bufs, int numThreads) {
    if (!bufs || !bufs->encoder || !bufs->decoder || !bufs->melFilters ||
        !bufs->posEmb || !bufs->vocab) return nullptr;
    auto* h = new WhisperEngine();
    h->num_threads = numThreads > 0 ? numThreads : 4;
    h->enc_buf.assign(static_cast<const char*>(bufs->encoder),
                      static_cast<const char*>(bufs->encoder) + bufs->encoderSize);
    h->dec_buf.assign(static_cast<const char*>(bufs->decoder),
                      static_cast<const char*>(bufs->decoder) + bufs->decoderSize);
    h->enc_interp.reset(MNN::Interpreter::createFromBuffer(h->enc_buf.data(), h->enc_buf.size()));
    h->dec_interp.reset(MNN::Interpreter::createFromBuffer(h->dec_buf.data(), h->dec_buf.size()));
    if (!h->enc_interp || !h->dec_interp) { h->set_error("createFromBuffer failed"); delete h; return nullptr; }
    auto cfg = cpu_config(h->num_threads);
    h->enc_session = h->enc_interp->createSession(cfg);
    h->dec_session = h->dec_interp->createSession(cfg);
    if (!h->enc_session || !h->dec_session) { h->set_error("createSession failed"); delete h; return nullptr; }

    const float* mf = static_cast<const float*>(bufs->melFilters);
    h->mel_filters.assign(mf, mf + bufs->melFiltersSize / sizeof(float));
    const float* pe = static_cast<const float*>(bufs->posEmb);
    h->pos_emb.assign(pe, pe + bufs->posEmbSize / sizeof(float));
    h->vocab = load_vocab(bufs->vocab, bufs->vocabSize);
    build_byte_unmap(h->byte_unmap);
    h->suppressed.assign(kVocab, 0);
    for (int sid : kSuppressTokens) if (sid >= 0 && sid < kVocab) h->suppressed[sid] = 1;
    if (h->mel_filters.size() != kNMels * kNBins || h->pos_emb.size() != 448 * kDim ||
        static_cast<int>(h->vocab.size()) < kVocab) {
        h->set_error("invalid asset sizes");
        delete h;
        return nullptr;
    }
    return h;
}

WhisperEngine* whisper_create(const char* encoderPath, const char* decoderPath,
                              const char* melFiltersPath, const char* posEmbPath,
                              const char* vocabPath, int numThreads) {
    auto enc = read_file(encoderPath), dec = read_file(decoderPath);
    auto mel = read_file(melFiltersPath), pos = read_file(posEmbPath);
    auto vocab = read_file(vocabPath);
    WhisperBuffers b{enc.data(), enc.size(), dec.data(), dec.size(),
                     mel.data(), mel.size(), pos.data(), pos.size(),
                     vocab.data(), vocab.size()};
    return whisper_create_from_buffers(&b, numThreads);
}

const char* whisper_recognize_pcm16(WhisperEngine* h, const short* pcm, int numSamples,
                                    int sampleRate) {
    if (!h || !pcm || numSamples <= 0) { if (h) h->set_error("invalid args"); return nullptr; }
    const std::vector<short> audio = resample(pcm, numSamples, sampleRate > 0 ? sampleRate : kSampleRate);
    const std::vector<float> mel = compute_mel(audio, h->mel_filters.data());
    std::vector<float> cross_k, cross_v;
    if (!h->run_encoder(mel, cross_k, cross_v)) return nullptr;

    std::vector<float> self_k(static_cast<size_t>(kLayers) * kHeads * kMaxTarget * kHeadDim, 0.0f);
    std::vector<float> self_v(self_k.size(), 0.0f);
    std::vector<float> logits;
    int valid = 0;

    // forced decoder ids: <|startoftranscript|>, <|zh|>, <|transcribe|>, <|notimestamps|>
    const int prefix[] = {kSOT, 50260, 50359, kNoTimestamps};
    for (int tok : prefix) {
        if (!h->run_decoder(tok, valid, cross_k, cross_v, self_k, self_v, logits)) return nullptr;
        ++valid;
    }
    std::vector<int> ids;
    for (int step = 0; step < kMaxTarget; ++step) {
        float best_v = -1e30f;
        int best = kEOT;
        for (int c = 0; c < kVocab; ++c) {
            if (!h->suppressed[c] && logits[c] > best_v) { best_v = logits[c]; best = c; }
        }
        if (best == kEOT) break;
        ids.push_back(best);
        if (step + 1 >= kMaxTarget) break;
        if (!h->run_decoder(best, valid, cross_k, cross_v, self_k, self_v, logits)) return nullptr;
        ++valid;
    }
    h->last_text = decode_tokens(ids, h->vocab, h->byte_unmap);
    return h->last_text.c_str();
}

const char* whisper_last_error(WhisperEngine* h) {
    return h ? h->error.c_str() : "null engine";
}

void whisper_destroy(WhisperEngine* h) {
    if (!h) return;
    if (h->dec_session) h->dec_interp->releaseSession(h->dec_session);
    if (h->enc_session) h->enc_interp->releaseSession(h->enc_session);
    delete h;
}
