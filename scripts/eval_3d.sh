#!/usr/bin/env bash
set -euo pipefail

CKPT=${1:-./checkpoints/fsbrnet_3d_stage2/last.ckpt}
python eval.py --ckpt "$CKPT" --mode 3D --data_root ./data --out_json ./logs/eval_3d.json
