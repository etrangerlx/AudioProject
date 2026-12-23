#!/bin/bash
# 宿主侧一键验证：fbank 精度 + logits 精度 + 样本文本一致性
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
PY=/home/leixian/workspaces/software/miniconda3/envs/env_MNN/bin/python
export LD_LIBRARY_PATH=/home/leixian/workspaces/projects/AIInfer/MNN/build
export PYTHONPATH=/tmp/pylibs
WAV=/media/leixian/Ventoy/DataSets/asr_datasets/ST-CMDS-20170001_1-OS/20170001P00035A0006.wav
rc=0

echo "== 1) fbank 对比 torchaudio =="
./build/asr_cli --model models/asr_ctc.mnn --vocab models/vocab.txt --wav "$WAV" --dump-fbank /tmp/cpp_fbank.bin 2>/dev/null
$PY scripts/verify_fbank.py --cpp /tmp/cpp_fbank.bin --wav "$WAV" || rc=1

echo "== 2) MNN vs ONNX logits =="
./build/asr_cli --model models/asr_ctc.mnn --vocab models/vocab.txt --wav "$WAV" --dump-logits /tmp/mnn_logits.bin 2>/dev/null
$PY scripts/verify_logits.py --cpp /tmp/mnn_logits.bin --wav "$WAV" || rc=1

echo "== 3) 样本文本一致性 =="
$PY scripts/verify_samples.py --num 5 || rc=1

[ "$rc" -eq 0 ] && echo "VERIFY_ALL_PASS" || echo "VERIFY_ALL_FAIL"
exit "$rc"
