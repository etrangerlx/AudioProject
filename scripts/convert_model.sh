#!/bin/bash
# ONNX -> MNN 模型转换
# 用法: scripts/convert_model.sh [onnx路径] [输出mnn路径]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ONNX="${1:-/home/leixian/workspaces/projects/ASR/models/asr_ctc.onnx}"
OUT="${2:-$ROOT/models/asr_ctc.mnn}"
MNNCONVERT="${MNNCONVERT:-/home/leixian/workspaces/projects/AIInfer/MNN/build/MNNConvert}"

mkdir -p "$(dirname "$OUT")"
"$MNNCONVERT" -f ONNX --modelFile "$ONNX" --MNNModel "$OUT" --optimizeLevel 1
cp /home/leixian/workspaces/projects/ASR/models/vocab.txt "$ROOT/models/vocab.txt"
cp /home/leixian/workspaces/projects/ASR/models/asr_ctc_config.json "$ROOT/models/deploy_config.json"
ls -la "$OUT" "$ROOT/models/vocab.txt"
echo "[convert] OK: $OUT"
