"""Training the models.

    python train.py ../eucaif/glitch_frames/sage_analytic_glitches_dense.yaml datasets/val.h5              # approach 1
    python train.py ../eucaif/glitch_frames/sage_analytic_glitches_dense.yaml datasets/val.h5 --approach 2 # approach 2

Approach 1: U-Net on the Q-transform tile energies, default features 64 128 256 512  -> models/unet_f64_*.pth
Approach 2: U-Net on the complex Q-tiles, default features 64 128 256             -> models/tile_unet_f64_*.pth

Rerunning this automatically handles interruptions in the training.
"""

import argparse
import os
import sys

import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")) # the SAGE repo root
from eucaif.glitch_frames.glitch_frames import GlitchFramesOnTheFly, StoredGlitchFrames
from sage.dsp.qtransform import QTransform
from model import QTiles, QTransformPairs, TilePairs, UNet

p = argparse.ArgumentParser()
p.add_argument("config", help="glitch config (YAML) for the training frames")
p.add_argument("val", help="stored validation frames (HDF5)")
p.add_argument("--approach", type=int, choices=[1, 2], default=1, help="1: Q-transform energies, 2: complex Q-tiles")
p.add_argument("--features", type=int, nargs="+", default=None,
               help="U-Net channels per level (default: 64 128 256 512 for approach 1, 64 128 256 for approach 2)")
p.add_argument("--batch-size", type=int, default=4)
p.add_argument("--epochs", type=int, default=50)
args = p.parse_args()
if args.features is None:
    args.features = [64, 128, 256, 512] if args.approach == 1 else [64, 128, 256]

device = "cuda" if torch.cuda.is_available() else "cpu"

train = GlitchFramesOnTheFly(args.config, batch_size=args.batch_size, batches_per_epoch=1000, seed=0, device=device)
train_loader = DataLoader(train, batch_size=None, num_workers=0)
val_loader = DataLoader(StoredGlitchFrames(args.val), batch_size=args.batch_size, num_workers=4)

# Q-transform (approach 1 uses the central 4s; approach 2 uses qt.tiles of the full 6s window)
fs = round(1 / float(train.t[1] - train.t[0])) # sample rate (4096 Hz)
qt = QTransform(fs, len(train.t), qrange=(45, 45), frange=(10, 1900), logf=True, fbin=256, tbin=896,
                outseg=(train.frame_slice[0] / fs, train.frame_slice[1] / fs)).to(device)

if args.approach == 1:
    channels, name = 1, "unet"
    train_pairs = QTransformPairs(train_loader, qt, device)
    val_pairs = QTransformPairs(val_loader, qt, device)
else:
    channels, name = 2, "tile_unet" # (real, imag)
    qtiles = QTiles(qt, n_poolings=len(args.features)) # row_scale is set below (from the checkpoint or fitted)
    train_pairs = TilePairs(train_loader, qtiles, device)
    val_pairs = TilePairs(val_loader, qtiles, device, random_crop=False)

# Model definition and parameter section
model = UNet(in_channels=channels, out_channels=channels, features=args.features).to(device)
loss_fn = nn.MSELoss()
optimizer = optim.AdamW(model.parameters(), lr=1e-3)
scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=4)
early_stopping_patience = 10

os.makedirs("models", exist_ok=True)
best_path = f"models/{name}_f{args.features[0]}_best.pth"
last_path = f"models/{name}_f{args.features[0]}_last.pth"

# loading model if already stored
start_epoch, best_val_loss, patience_counter = 0, float("inf"), 0
ckpt = None
if os.path.exists(last_path):
    ckpt = torch.load(last_path, map_location=device)
    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])
    scheduler.load_state_dict(ckpt["scheduler"])
    start_epoch, best_val_loss, patience_counter = ckpt["epoch"] + 1, ckpt["best_val_loss"], ckpt["patience_counter"]
    print(f"resuming from {last_path} at epoch {start_epoch + 1}")

if args.approach == 2:
    # the row scale has to stay the same for the whole training (and inference), so a resumed run reuses it
    if ckpt is not None:
        qtiles.row_scale = ckpt["row_scale"].to(device)
    else:
        qtiles.fit_row_scale(train, device)

def save_checkpoint(path):
    state = {"model": model.state_dict(),
             "optimizer": optimizer.state_dict(),
             "scheduler": scheduler.state_dict(),
             "epoch": epoch,
             "best_val_loss": best_val_loss,
             "patience_counter": patience_counter,
             "features": args.features,
             "approach": args.approach}
    if args.approach == 2:
        state["row_scale"] = qtiles.row_scale.cpu() # needed to turn the model output back into tiles
    torch.save(state, path)

def run_epoch(pairs, training:bool):
    """Forward pass with weight updates determined by training"""
    model.train(training)
    losses = []
    for inp, target in tqdm(pairs, leave=False):
        # enables gradient updates if training is true and is being done on GPU.
        # Additionallly convolutions are done in bf16 (half the activation memory), and loss computed in fp32
        # (autocast is only applied in the case of GPU since bf16 is slow on most CPUs but optimized for GPUs)
        with torch.set_grad_enabled(training), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
            loss = loss_fn(model(inp).float(), target)
        if training:
            # Backward pass (bf16 has fp32's range, so no GradScaler is needed)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        losses.append(loss.item())
    return sum(losses) / len(losses)

# main training loop
for epoch in range(start_epoch, args.epochs):
    train.set_epoch(epoch)
    train_loss = run_epoch(train_pairs, training=True)
    val_loss = run_epoch(val_pairs, training=False)
    scheduler.step(val_loss)
    print(f"Epoch {epoch + 1}/{args.epochs} | train {train_loss:.4f} | val {val_loss:.4f} "
          f"| lr {optimizer.param_groups[0]['lr']:.1e}", flush=True)

    if val_loss < best_val_loss:
        best_val_loss, patience_counter = val_loss, 0
        save_checkpoint(best_path)
    else:
        patience_counter += 1
    save_checkpoint(last_path)

    if patience_counter >= early_stopping_patience:
        print("Early stopping.")
        break
