#!/bin/bash
# ONNX -> MNN 模型转换
# 用法: scripts/convert_model.sh [onnx路径] [输出mnn路径]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ONNX_DIR="${ONNX_DIR:-/home/leixian/workspaces/projects/PytorchProject/models}"
ONNX="${1:-$ONNX_DIR/asr_ctc.onnx}"
OUT="${2:-$ROOT/models/asr_ctc.mnn}"
MNNCONVERT="${MNNCONVERT:-/home/leixian/workspaces/projects/AIInfer/MNN/build/MNNConvert}"

mkdir -p "$(dirname "$OUT")"
"$MNNCONVERT" -f ONNX --modelFile "$ONNX" --MNNModel "$OUT" --optimizeLevel 1
cp "$(dirname "$ONNX")/vocab.txt" "$ROOT/models/vocab.txt"
cp "$(dirname "$ONNX")/asr_ctc_config.json" "$ROOT/models/deploy_config.json"
cp "$OUT" "$ROOT/app/app/src/main/assets/asr_ctc.mnn"
cp "$ROOT/models/vocab.txt" "$ROOT/app/app/src/main/assets/vocab.txt"
ls -la "$OUT" "$ROOT/models/vocab.txt"
echo "[convert] OK: $OUT"
