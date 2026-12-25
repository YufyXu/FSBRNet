#!/usr/bin/env bash
set -euo pipefail

CKPT=${1:-./checkpoints/fsbrnet_5d_stage2_polish/last.ckpt}
python eval.py --ckpt "$CKPT" --mode 5D --data_root ./data --gopro_tile 256 --gopro_overlap 64 --out_json ./logs/eval_5d.json
