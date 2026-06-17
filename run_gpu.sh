#!/usr/bin/env bash
# Launch GPU training, overwriting the previous run.
# Results always go to runs/gpu_latest (wiped first), so each run replaces the last.
set -euo pipefail

cd "$(dirname "$0")"

PY=/home/ics-5/anaconda3/bin/python   # torch 2.9.0+cu128, CUDA works (NOT /usr/bin/python3, which is cu130/broken)
SAVE_DIR=runs/gpu_latest

# Refuse to start if a training run is already alive (avoid clobbering an in-progress run).
if pgrep -af "python.*train.py" >/dev/null; then
    echo "A train.py process is already running. Stop it first with: pkill -f 'python.*train.py'"
    exit 1
fi

# Clean overwrite: remove last run's results entirely.
rm -rf "$SAVE_DIR"
mkdir -p "$SAVE_DIR"

nohup "$PY" -u train.py \
    --device cuda \
    --episodes 5000 \
    --splitter_ckpt checkpoints/ib_splitter.pt \
    --codec_ckpt checkpoints/codec.pt \
    --mujoco_xml assets/two_panda_scene.xml \
    --save_dir "$SAVE_DIR" \
    > "$SAVE_DIR/train.log" 2>&1 &

echo "Started GPU training (PID $!). Saving to $SAVE_DIR/"
echo "Follow with: tail -f $SAVE_DIR/train.log"
