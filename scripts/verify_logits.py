#!/usr/bin/env python
"""对比 MNN(经 asr_cli dump) 与 ONNX Runtime 的 log_probs。
用法: verify_logits.py --cpp mnn_logits.bin --wav W [--onnx models/asr_ctc.onnx]
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from ref_onnx import wav_to_fbank  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cpp", required=True)
    p.add_argument("--wav", required=True)
    p.add_argument("--onnx", default="/home/leixian/workspaces/projects/PytorchProject/models/asr_ctc.onnx")
    args = p.parse_args()

    with open(args.cpp, "rb") as f:
        t2 = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
        vocab = int(np.frombuffer(f.read(4), dtype=np.int32)[0])
        mnn = np.frombuffer(f.read(t2 * vocab * 4), dtype=np.float32).reshape(t2, vocab)

    import onnxruntime as ort
    feats = wav_to_fbank(args.wav)
    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    ref, ref_len = sess.run(None, {
        "fbank": feats.unsqueeze(0).numpy(),
        "input_lengths": np.array([feats.shape[0]], dtype=np.int64),
    })
    ref = ref[0, :ref_len[0]]

    n = min(t2, ref.shape[0])
    mnn, ref = mnn[:n], ref[:n]
    # 只校验对 CTC 解码有意义的区域：每帧 top-10 候选（log_prob > 帧内最大值-10）
    mask = ref > ref.max(axis=1, keepdims=True) - 10.0
    diff = np.abs(mnn[mask] - ref[mask])
    argmax_match = bool((mnn.argmax(1) == ref.argmax(1)).all())
    print(f"frames: mnn={t2} onnx={ref.shape[0]} vocab={vocab}")
    print(f"top10-candidate region max_abs_diff={diff.max():.6e}  "
          f"mean_abs_diff={diff.mean():.6e}")
    print(f"argmax mismatches: {(mnn.argmax(1) != ref.argmax(1)).sum()} / {n}")
    ok = t2 == ref.shape[0] and diff.max() <= 1e-3 and argmax_match
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
