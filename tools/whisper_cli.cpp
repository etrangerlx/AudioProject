// Whisper MNN 宿主验证 CLI
#include "whisper_sdk.h"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

static std::vector<char> read_file(const char* path) {
    FILE* f = fopen(path, "rb");
    if (!f) return {};
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    std::vector<char> b(static_cast<size_t>(n));
    size_t got = fread(b.data(), 1, b.size(), f);
    fclose(f);
    if (got != b.size()) return {};
    return b;
}

int main(int argc, char** argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s <test.wav> <models_dir>\n", argv[0]);
        return 1;
    }
    const char* wav = argv[1];
    const std::string dir = argv[2];
    auto enc = read_file((dir + "/whisper_encoder.mnn").c_str());
    auto dec = read_file((dir + "/whisper_decoder.mnn").c_str());
    auto mel = read_file((dir + "/whisper_mel_filters.bin").c_str());
    auto pos = read_file((dir + "/whisper_pos_emb.bin").c_str());
    auto vocab = read_file((dir + "/whisper_vocab.txt").c_str());
    WhisperBuffers buf{enc.data(), enc.size(), dec.data(), dec.size(),
                       mel.data(), mel.size(), pos.data(), pos.size(),
                       vocab.data(), vocab.size()};
    auto t0 = std::chrono::steady_clock::now();
    WhisperEngine* h = whisper_create_from_buffers(&buf, 4);
    if (!h) { fprintf(stderr, "create failed\n"); return 1; }
    auto t1 = std::chrono::steady_clock::now();

    FILE* f = fopen(wav, "rb");
    if (!f) { fprintf(stderr, "open wav failed\n"); return 1; }
    fseek(f, 44, SEEK_SET);
    std::vector<short> pcm(480000);
    size_t got = fread(pcm.data(), sizeof(short), pcm.size(), f);
    fclose(f);
    if (argc > 3) {
        // debug: dump raw pcm for python side comparison
        FILE* df = fopen(argv[3], "wb");
        fwrite(pcm.data(), sizeof(short), got, df);
        fclose(df);
    }
    const char* text = whisper_recognize_pcm16(h, pcm.data(), static_cast<int>(got), 16000);
    auto t2 = std::chrono::steady_clock::now();
    double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    double infer_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
    if (!text) { fprintf(stderr, "recognize failed: %s\n", whisper_last_error(h)); whisper_destroy(h); return 1; }
    printf("[whisper] samples=%zu load=%.0fms infer=%.0fms text=%s\n", got, load_ms, infer_ms, text);
    whisper_destroy(h);
    return 0;
}
