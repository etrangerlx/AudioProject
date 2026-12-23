#!/usr/bin/env python
"""对比 C++ fbank 与 torchaudio 参考特征。
先运行: asr_cli --model ... --vocab ... --wav W --dump-fbank cpp.bin
然后:   verify_fbank.py --cpp cpp.bin --wav W --ref-features ref.npy
"""
import argparse
import subprocess
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from ref_onnx import wav_to_fbank  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpp", required=True, help="asr_cli dump 的 fbank 二进制")
    p.add_argument("--wav", required=True)
    p.add_argument("--save-ref")
    args = p.parse_args()

    with open(args.cpp, "rb") as f:
        t = np.frombuffer(f.read(4), dtype=np.int32)[0]
        cpp = np.frombuffer(f.read(t * 80 * 4), dtype=np.float32).reshape(t, 80)

    ref = wav_to_fbank(args.wav).numpy()
    if args.save_ref:
        np.save(args.save_ref, ref)

    n = min(t, ref.shape[0])
    diff = np.abs(cpp[:n] - ref[:n])
    print(f"frames: cpp={t} ref={ref.shape[0]}")
    print(f"max_abs_diff={diff.max():.6e}  mean_abs_diff={diff.mean():.6e}")
    ok = t == ref.shape[0] and diff.max() <= 1e-3
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
