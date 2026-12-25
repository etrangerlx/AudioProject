// silero-vad MNN 流式推理验证（宿主 x86_64 / Android arm64 通用）
// 用法: vad_cli --model silero_vad.mnn --wav test.wav [--dump out.txt]
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <string>
#include <vector>
#include <chrono>
#include <MNN/Interpreter.hpp>
#include <MNN/Tensor.hpp>

static bool read_wav_pcm16(const char* path, std::vector<int16_t>& pcm, int& sr, int& ch) {
    FILE* f = fopen(path, "rb");
    if (!f) return false;
    uint8_t hdr[12];
    if (fread(hdr, 1, 12, f) != 12 || memcmp(hdr, "RIFF", 4) || memcmp(hdr + 8, "WAVE", 4)) { fclose(f); return false; }
    bool got_fmt = false;
    while (true) {
        uint8_t ch8[8];
        if (fread(ch8, 1, 8, f) != 8) break;
        uint32_t sz = ch8[4] | (ch8[5] << 8) | (ch8[6] << 16) | ((uint32_t)ch8[7] << 24);
        if (!memcmp(ch8, "fmt ", 4)) {
            uint8_t fmt[40];
            uint32_t rd = sz < 40 ? sz : 40;
            if (fread(fmt, 1, rd, f) != rd) { fclose(f); return false; }
            fseek(f, sz - rd, SEEK_CUR);
            uint16_t fmt_tag = fmt[0] | (fmt[1] << 8);
            ch = fmt[2] | (fmt[3] << 8);
            sr = fmt[4] | (fmt[5] << 8) | (fmt[6] << 16) | ((uint32_t)fmt[7] << 24);
            if (fmt_tag != 1) { fclose(f); return false; } // 仅 PCM
            got_fmt = true;
        } else if (!memcmp(ch8, "data", 4)) {
            if (!got_fmt) { fclose(f); return false; }
            std::vector<uint8_t> buf(sz);
            if (fread(buf.data(), 1, sz, f) != sz) { fclose(f); return false; }
            pcm.resize(sz / 2);
            memcpy(pcm.data(), buf.data(), pcm.size() * 2);
            fclose(f);
            return true;
        } else {
            fseek(f, sz, SEEK_CUR);
        }
    }
    fclose(f);
    return false;
}

int main(int argc, char** argv) {
    const char* modelPath = nullptr;
    const char* wavPath = nullptr;
    const char* dumpPath = nullptr;
    for (int i = 1; i + 1 < argc; i += 2) {
        if (!strcmp(argv[i], "--model")) modelPath = argv[i + 1];
        else if (!strcmp(argv[i], "--wav")) wavPath = argv[i + 1];
        else if (!strcmp(argv[i], "--dump")) dumpPath = argv[i + 1];
    }
    if (!modelPath || !wavPath) { fprintf(stderr, "usage: %s --model x.mnn --wav x.wav [--dump out.txt]\n", argv[0]); return 1; }

    std::vector<int16_t> pcm; int sr = 0, ch = 0;
    if (!read_wav_pcm16(wavPath, pcm, sr, ch)) { fprintf(stderr, "read wav failed\n"); return 1; }
    if (sr != 16000 || ch != 1) { fprintf(stderr, "expect 16k mono, got sr=%d ch=%d\n", sr, ch); return 1; }
    printf("wav: sr=%d samples=%zu dur=%.2fs\n", sr, pcm.size(), pcm.size() / (double)sr);

    auto interp = std::unique_ptr<MNN::Interpreter>(MNN::Interpreter::createFromFile(modelPath));
    if (!interp) { fprintf(stderr, "load model failed\n"); return 1; }
    MNN::ScheduleConfig cfg;
    cfg.numThread = 1;
    MNN::Session* session = interp->createSession(cfg);
    if (!session) { fprintf(stderr, "createSession failed\n"); return 1; }

    MNN::Tensor* inT = interp->getSessionInput(session, "input");
    MNN::Tensor* stT = interp->getSessionInput(session, "state");
    MNN::Tensor* outT = interp->getSessionOutput(session, "output");
    MNN::Tensor* stNT = interp->getSessionOutput(session, "stateN");
    printf("input dims: ");
    for (int d : inT->shape()) printf("%d ", d);
    printf("| state dims: ");
    for (int d : stT->shape()) printf("%d ", d);
    printf("\n");

    const int CHUNK = 512, CTX = 64;
    std::vector<float> context(CTX, 0.f);
    std::vector<float> state(2 * 1 * 128, 0.f);
    std::vector<float> probs;

    double total_ms = 0;
    int nchunks = 0;
    for (size_t i = 0; i + CHUNK <= pcm.size(); i += CHUNK) {
        // 输入 = 64 ctx + 512 当前
        MNN::Tensor in_host(inT, inT->getDimensionType());
        float* ih = in_host.host<float>();
        for (int k = 0; k < CTX; ++k) ih[k] = context[k];
        for (int k = 0; k < CHUNK; ++k) ih[CTX + k] = pcm[i + k] / 32768.f;
        inT->copyFromHostTensor(&in_host);

        MNN::Tensor st_host(stT, stT->getDimensionType());
        memcpy(st_host.host<float>(), state.data(), state.size() * sizeof(float));
        stT->copyFromHostTensor(&st_host);

        auto t0 = std::chrono::steady_clock::now();
        if (interp->runSession(session) != MNN::NO_ERROR) { fprintf(stderr, "runSession failed @%zu\n", i); return 1; }
        auto t1 = std::chrono::steady_clock::now();
        total_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
        nchunks++;

        MNN::Tensor out_host(outT, outT->getDimensionType());
        outT->copyToHostTensor(&out_host);
        probs.push_back(out_host.host<float>()[0]);

        MNN::Tensor stn_host(stNT, stNT->getDimensionType());
        stNT->copyToHostTensor(&stn_host);
        memcpy(state.data(), stn_host.host<float>(), state.size() * sizeof(float));

        for (int k = 0; k < CTX; ++k) context[k] = pcm[i + k] / 32768.f;
    }
    printf("chunks=%d per_chunk=%.3fms\n", nchunks, total_ms / nchunks);

    if (dumpPath) {
        FILE* f = fopen(dumpPath, "w");
        for (float p : probs) fprintf(f, "%.8f\n", p);
        fclose(f);
    }
    int speech = 0; for (float p : probs) speech += p > 0.5f;
    printf("speech_frames=%d/%d (%.1f%%)\n", speech, (int)probs.size(), 100.0 * speech / probs.size());
    return 0;
}
