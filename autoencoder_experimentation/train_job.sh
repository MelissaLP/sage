#!/bin/bash
# What a train.sub job runs, inside the GPU container, in the job's sandbox (sage/, eucaif/, the .py files, models/).
# 1. makes the validation set (datasets/ is not transferred; same settings as the local val.h5)
# 2. trains, resuming from models/unet_f*_last.pth (or tile_unet_f*_last.pth) if an earlier (evicted) run left one
# Arguments are passed on to train.py (e.g. --approach 2 --batch-size 32 --epochs 50).
set -e

# Show the GPU in the .out log. Some nodes don't pass the nvidia-smi program into the container,
# so it is only informational ("|| true"); the real check is whether PyTorch can use a GPU.
nvidia-smi || true
# fails the job early if there is no usable GPU (otherwise train.py would silently run on the CPU)
python -c "import torch; assert torch.cuda.is_available(), 'no usable GPU'; print('GPU:', torch.cuda.get_device_name())"

CONFIG=eucaif/glitch_frames/sage_analytic_glitches_dense.yaml
mkdir -p datasets models
PYTHONPATH=. python eucaif/glitch_frames/make_glitch_dataset.py $CONFIG --n-frames 10000 --seed 1 \
    --out datasets/val.h5 --device cuda

python train.py $CONFIG datasets/val.h5 "$@"
