#!/usr/bin/env python
"""批量对比 C++ SDK(asr_cli) 与 Python(ONNX) 识别文本。
用法: verify_samples.py --manifest data/dev.txt --num 5 [--build build/asr_cli]
"""
import argparse
import subprocess
import sys
import os

PY = "/home/leixian/workspaces/software/miniconda3/envs/env_MNN/bin/python"
PYLIBS = "/tmp/pylibs"
HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", default="/home/leixian/workspaces/projects/ASR/data/dev.txt")
    p.add_argument("--num", type=int, default=5)
    p.add_argument("--asr_cli", default="build/asr_cli")
    args = p.parse_args()

    with open(args.manifest, encoding="utf-8") as f:
        wavs = [line.split("\t")[0] for line in f if line.strip()][: args.num]

    env = dict(os.environ, LD_LIBRARY_PATH="/home/leixian/workspaces/projects/AIInfer/MNN/build")
    n_pass = 0
    for wav in wavs:
        cpp = subprocess.run([args.asr_cli, "--model", "models/asr_ctc.mnn",
                              "--vocab", "models/vocab.txt", "--wav", wav],
                             capture_output=True, text=True, env=env, check=True)
        cpp_text = cpp.stdout.strip().splitlines()[-1].strip()  # 最后一行是识别文本（前面是 MNN 库信息）
        ref = subprocess.run([PY, os.path.join(HERE, "ref_onnx.py"),
                              "--onnx", "/home/leixian/workspaces/projects/ASR/models/asr_ctc.onnx",
                              "--vocab", "models/vocab.txt", "--wav", wav],
                             capture_output=True, text=True, env=dict(os.environ, PYTHONPATH=PYLIBS))
        ref_text = ref.stdout.strip()
        ok = cpp_text == ref_text
        n_pass += ok
        print(f"{'PASS' if ok else 'FAIL'}  {os.path.basename(wav)}")
        print(f"  cpp: {cpp_text}")
        print(f"  ref: {ref_text}")
    print(f"\n{n_pass}/{len(wavs)} matched")
    sys.exit(0 if n_pass == len(wavs) else 1)


if __name__ == "__main__":
    main()
