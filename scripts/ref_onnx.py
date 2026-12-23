#!/usr/bin/env python
"""参考实现：torchaudio fbank + ONNX Runtime 推理 + 贪心解码。
用法:
  ref_onnx.py --wav a.wav                       # 打印参考文本
  ref_onnx.py --wav a.wav --dump-features f.npy # 导出特征供 C++ 对比
  ref_onnx.py --wav a.wav --dump-logits l.npy   # 导出 log_probs 供 C++ 对比
"""
import argparse
import sys

import numpy as np

SR = 16000
NUM_MEL = 80


def wav_to_fbank(path):
    import torch
    import torchaudio
    import wave
    with wave.open(path, "rb") as w:
        sr, nch, width = w.getframerate(), w.getnchannels(), w.getsampwidth()
        pcm = w.readframes(w.getnframes())
    if width != 2:
        sys.exit("only 16-bit PCM supported")
    audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768.0
    audio = audio.reshape(-1, nch).mean(axis=1)
    if sr != SR:
        n = int(round(len(audio) * SR / sr))
        audio = np.interp(np.linspace(0, len(audio) - 1, n), np.arange(len(audio)), audio)
    feats = torchaudio.compliance.kaldi.fbank(
        torch.from_numpy(audio).unsqueeze(0),
        num_mel_bins=NUM_MEL, frame_length=25, frame_shift=10,
        sample_frequency=SR, dither=0.0, low_freq=20.0, high_freq=0.0,
    )
    if feats.shape[0] > 1:
        feats = (feats - feats.mean(0, keepdim=True)) / feats.std(0, keepdim=True).clamp_min(1e-5)
    return feats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--onnx", default="models/asr_ctc.onnx")
    p.add_argument("--vocab", default="models/vocab.txt")
    p.add_argument("--wav", required=True)
    p.add_argument("--dump-features")
    p.add_argument("--dump-logits")
    args = p.parse_args()

    feats = wav_to_fbank(args.wav)
    if args.dump_features:
        np.save(args.dump_features, feats.numpy())
        print(f"[ref] features dumped: {tuple(feats.shape)} -> {args.dump_features}", file=sys.stderr)

    import onnxruntime as ort
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    x = feats.unsqueeze(0).numpy()
    lengths = np.array([feats.shape[0]], dtype=np.int64)
    log_probs, out_lens = sess.run(None, {"fbank": x, "input_lengths": lengths})
    if args.dump_logits:
        np.save(args.dump_logits, log_probs)
        print(f"[ref] logits dumped: {tuple(log_probs.shape)} -> {args.dump_logits}", file=sys.stderr)

    tokens = [l.rstrip("\n") for l in open(args.vocab, encoding="utf-8") if l.strip()]
    ids, prev = [], -1
    for t in range(int(out_lens[0])):
        best = int(np.argmax(log_probs[0, t]))
        if best != 0 and best != prev:
            ids.append(best)
        prev = best
    text = "".join(tokens[i] for i in ids if 0 <= i < len(tokens))
    print(text)


if __name__ == "__main__":
    main()
