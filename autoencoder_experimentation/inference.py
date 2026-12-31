"""
Running the deep learning models from model.py.

For Approach 1: Applied on stored glitch frame files (hdf5). Prints the MSE losses and saves plots of the first few frames.

Generate the stored frames for validation first. From the SAGE repo root:

    mkdir -p autoencoder_experimentation/datasets
    PYTHONPATH=. python eucaif/glitch_frames/make_glitch_dataset.py eucaif/glitch_frames/sage_analytic_glitches_dense.yaml \\
        --n-frames 10000 --seed 1 --out autoencoder_experimentation/datasets/val.h5 [--device cuda]
    PYTHONPATH=. python eucaif/glitch_frames/make_glitch_dataset.py eucaif/glitch_frames/sage_analytic_glitches_dense.yaml \\
        --n-frames 10000 --seed 2 --out autoencoder_experimentation/datasets/test.h5 [--device cuda]

Then, from autoencoder_experimentation/:

    python inference.py models/unet_f64_best.pth datasets/test.h5 --n-frames 1000

Prints MSE of the model along with plots of the first few frames (saved as PNGs in --plot-dir, default plots/).
"""

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
import matplotlib
matplotlib.use("Agg") # no display so that the code keeps running
import matplotlib.pyplot as plt
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from model import QTransformPairs, UNet, load_model
from eucaif.glitch_frames.glitch_frames import StoredGlitchFrames
from sage.dsp.qtransform import QTransform

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("h5", help="stored frames (HDF5)")
p.add_argument("--n-frames", type=int, default=1000)
p.add_argument("--n-plots", type=int, default=4)
p.add_argument("--plot-dir", default="plots")
args = p.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
features = torch.load(args.checkpoint, map_location="cpu")["features"]
model, ckpt = load_model(args.checkpoint, UNet(in_channels=1, out_channels=1, features=features), device)

frames = StoredGlitchFrames(args.h5)

# Computing the q transform for the central 4 seconds of the data
fs = round(1 / float(frames.t[1] - frames.t[0])) # sample rate (4096 Hz)
qt = QTransform(fs, len(frames.t), qrange=(45, 45), frange=(10, 1900), logf=True, fbin=256, tbin=896,
                outseg=(frames.frame_slice[0] / fs, frames.frame_slice[1] / fs)).to(device)
pairs = QTransformPairs(DataLoader(Subset(frames, range(min(args.n_frames, len(frames)))), batch_size=1, num_workers=4), qt, device)

os.makedirs(args.plot_dir, exist_ok=True)

freqs = qt.frequencies.cpu().numpy()
t0 = float(frames.t[frames.frame_slice[0]] - frames.t[0]) # frame start in the padded series
times = qt.times.cpu().numpy() - t0 # seconds from the frame start
extent = (times[0], times[-1], len(freqs) - 0.5, -0.5)
tick_f = [f for f in (16, 32, 64, 128, 256, 512, 1024) if freqs[0] <= f <= freqs[-1]]
tick_rows = [len(freqs) - 1 - abs(freqs - f).argmin() for f in tick_f] # row 0 is the highest frequency

mse_model, mse_identity = [], []
for i, (inp, target) in enumerate(tqdm(pairs)):
    # convolutions in bf16 on a GPU (half the activation memory); output back to fp32 for the MSE
    with torch.no_grad(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        out = model(inp).float()

    # MSE errors for the model outputs vs target and for the input vs target 
    mse_model.append((out - target).pow(2).mean().item())
    mse_identity.append((inp - target).pow(2).mean().item()) # "do nothing" baseline

    if i < args.n_plots: # input, output, target and error, as in the notebook
        inp, out, target = inp[0, 0].cpu(), out[0, 0].cpu(), target[0, 0].cpu()

        fig, axes = plt.subplots(4, 1, figsize=(12, 12), constrained_layout=True)
        for ax, title, img in zip(axes, ["input", "model output", "target"], [inp, out, target]):
            im = ax.imshow(img, aspect="auto", extent=extent, vmin=0, vmax=3.3)
            ax.set_title(title)
            cbar = fig.colorbar(im, ax=ax, pad=0.01, extend="max", ticks=[0, 0.5, 1, 1.5, 2, 2.5, 3])
            cbar.set_label("log(1 + E)", fontsize=11)
            cbar.ax.tick_params(labelsize=10)

        im = axes[3].imshow(out - target, aspect="auto", extent=extent, cmap="RdBu_r", vmin=-1, vmax=1)
        axes[3].set_title(f"output - target (MSE {mse_model[-1]:.4f})")
        # extend="both": values beyond +/-1 are shown in the end colours
        cbar = fig.colorbar(im, ax=axes[3], pad=0.01, extend="both", ticks=[-1, -0.5, 0, 0.5, 1])
        cbar.set_label("difference in log(1 + E)", fontsize=11)
        cbar.ax.tick_params(labelsize=10)
        for ax in axes:
            ax.set_yticks(tick_rows, [str(f) for f in tick_f])
            ax.set_ylabel("frequency [Hz]")
        axes[3].set_xlabel("time in frame [s]")
        fig.savefig(f"{args.plot_dir}/frame_{i:04d}.pdf")
        plt.close(fig)

print(f"{len(mse_model)} frames | MSE model {sum(mse_model) / len(mse_model):.4f} "
      f"| input vs target {sum(mse_identity) / len(mse_identity):.4f}")