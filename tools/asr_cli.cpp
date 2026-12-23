// 命令行识别工具: wav/pcm -> 中文文本
// 用法:
//   asr_cli --model models/asr_ctc.mnn --vocab models/vocab.txt --wav test.wav
//   asr_cli ... --pcm audio.pcm --sr 16000
//   asr_cli ... --wav test.wav --dump-fbank feats.bin
#include "asr_sdk.h"

#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <string>
#include <vector>
#include <chrono>

namespace {

// 最小 RIFF WAV 解析：16-bit PCM，mono/stereo
bool read_wav(const char* path, std::vector<short>& pcm, int& sample_rate) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    char riff[4], wave[4];
    unsigned char hdr[44];
    if (fread(riff, 1, 4, f) != 4 || memcmp(riff, "RIFF", 4) != 0) { fclose(f); return false; }
    fseek(f, 8, SEEK_SET);
    if (fread(wave, 1, 4, f) != 4 || memcmp(wave, "WAVE", 4) != 0) { fclose(f); return false; }

    short fmt_tag = 0, channels = 0, bits = 0;
    unsigned rate = 0;
    long data_off = -1, data_size = 0;
    // 遍历 chunk
    while (true) {
        unsigned char ch_hdr[8];
        if (fread(ch_hdr, 1, 8, f) != 8) break;
        const long sz = static_cast<long>(ch_hdr[4]) | (static_cast<long>(ch_hdr[5]) << 8) |
                        (static_cast<long>(ch_hdr[6]) << 16) | (static_cast<long>(ch_hdr[7]) << 24);
        if (memcmp(ch_hdr, "fmt ", 4) == 0) {
            unsigned char fmt[16];
            if (sz < 16 || fread(fmt, 1, 16, f) != 16) { fclose(f); return false; }
            fmt_tag = static_cast<short>(fmt[0] | (fmt[1] << 8));
            channels = static_cast<short>(fmt[2] | (fmt[3] << 8));
            rate = fmt[4] | (fmt[5] << 8) | (fmt[6] << 16) | (fmt[7] << 24);
            bits = static_cast<short>(fmt[14] | (fmt[15] << 8));
            if (sz > 16) fseek(f, sz - 16, SEEK_CUR);
        } else if (memcmp(ch_hdr, "data", 4) == 0) {
            data_off = ftell(f);
            data_size = sz;
            fseek(f, sz, SEEK_CUR);
        } else {
            fseek(f, (sz + 1) & ~1L, SEEK_CUR);
        }
    }
    fclose(f);
    if (data_off < 0 || fmt_tag != 1 || bits != 16) return false;

    FILE* f2 = fopen(path, "rb");
    fseek(f2, data_off, SEEK_SET);
    std::vector<short> raw(static_cast<size_t>(data_size) / 2);
    const size_t got = fread(raw.data(), 2, raw.size(), f2);
    fclose(f2);
    raw.resize(got);
    sample_rate = static_cast<int>(rate);
    if (channels <= 1) {
        pcm = std::move(raw);
    } else {
        pcm.reserve(raw.size() / channels);
        for (size_t i = 0; i + channels <= raw.size(); i += channels) {
            int acc = 0;
            for (int c = 0; c < channels; ++c) acc += raw[i + c];
            pcm.push_back(static_cast<short>(acc / channels));
        }
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    const char* model = nullptr;
    const char* vocab = nullptr;
    const char* wav_path = nullptr;
    const char* pcm_path = nullptr;
    const char* dump_fbank = nullptr;
    const char* dump_logits = nullptr;
    int sr = 16000;
    int threads = 4;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return (i + 1 < argc) ? argv[++i] : nullptr; };
        if (a == "--model") model = next();
        else if (a == "--vocab") vocab = next();
        else if (a == "--wav") wav_path = next();
        else if (a == "--pcm") pcm_path = next();
        else if (a == "--sr") sr = std::atoi(next());
        else if (a == "--threads") threads = std::atoi(next());
        else if (a == "--dump-fbank") dump_fbank = next();
    else if (a == "--dump-logits") dump_logits = next();
        else { fprintf(stderr, "unknown arg: %s\n", a.c_str()); return 2; }
    }
    if (!model || !vocab || (!wav_path && !pcm_path)) {
        fprintf(stderr, "usage: asr_cli --model M --vocab V (--wav F | --pcm F [--sr R]) [--threads N] [--dump-fbank F]\n");
        return 2;
    }

    std::vector<short> pcm;
    int input_sr = sr;
    if (wav_path) {
        if (!read_wav(wav_path, pcm, input_sr)) {
            fprintf(stderr, "read wav failed: %s (需 16-bit PCM)\n", wav_path);
            return 1;
        }
    } else {
        FILE* f = fopen(pcm_path, "rb");
        if (!f) { fprintf(stderr, "open pcm failed: %s\n", pcm_path); return 1; }
        fseek(f, 0, SEEK_END);
        const long size = ftell(f);
        fseek(f, 0, SEEK_SET);
        pcm.resize(size / 2);
        const size_t got = fread(pcm.data(), 2, pcm.size(), f);
        fclose(f);
        pcm.resize(got);
    }
    if (pcm.empty()) { fprintf(stderr, "empty audio\n"); return 1; }
    fprintf(stderr, "[asr_cli] samples=%zu sr=%d\n", pcm.size(), input_sr);

    const auto t0 = std::chrono::steady_clock::now();
    AsrEngine* eng = asr_create(model, vocab, threads);
    if (!eng) { fprintf(stderr, "asr_create failed\n"); return 1; }

    if (dump_fbank) {
        float* feats = nullptr;
        const int t = asr_debug_fbank(eng, pcm.data(), static_cast<int>(pcm.size()),
                                      input_sr, &feats);
        FILE* f = fopen(dump_fbank, "wb");
        if (f) {
            fwrite(&t, sizeof(int), 1, f);
            fwrite(feats, sizeof(float), static_cast<size_t>(t) * 80, f);
            fclose(f);
        }
        free(feats);
        asr_destroy(eng);
        fprintf(stderr, "[asr_cli] fbank dumped: frames=%d -> %s\n", t, dump_fbank);
        return 0;
    }

    if (dump_logits) {
        float* logits = nullptr;
        int vocab = 0;
        const int t2 = asr_debug_logits(eng, pcm.data(), static_cast<int>(pcm.size()),
                                        input_sr, &logits, &vocab);
        FILE* f = fopen(dump_logits, "wb");
        if (f) {
            fwrite(&t2, sizeof(int), 1, f);
            fwrite(&vocab, sizeof(int), 1, f);
            fwrite(logits, sizeof(float), static_cast<size_t>(t2) * vocab, f);
            fclose(f);
        }
        free(logits);
        asr_destroy(eng);
        fprintf(stderr, "[asr_cli] logits dumped: frames=%d vocab=%d -> %s\n", t2, vocab, dump_logits);
        return 0;
    }

    const auto t1 = std::chrono::steady_clock::now();
    const char* text = asr_recognize_pcm16(eng, pcm.data(), static_cast<int>(pcm.size()),
                                           input_sr);
    const auto t2 = std::chrono::steady_clock::now();
    const double audio_sec = static_cast<double>(pcm.size()) / input_sr;
    const double infer_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    if (!text) {
        fprintf(stderr, "recognize failed: %s\n", asr_last_error(eng));
        asr_destroy(eng);
        return 1;
    }
    const double create_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    printf("%s\n", text);
    fprintf(stderr, "[asr_cli] audio=%.2fs infer=%.0fms (load=%.0fms) RTF=%.3f\n",
            audio_sec, infer_ms, create_ms, infer_ms / 1000.0 / audio_sec);
    asr_destroy(eng);
    return 0;
}
