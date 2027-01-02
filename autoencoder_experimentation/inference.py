"""
Running the deep learning models from model.py.

Applied on stored glitch frame files (hdf5). The approach is read from the checkpoint.
For Approach 1: Prints the MSE losses and saves plots of the first few frames.
For Approach 2: Prints the background relative error and the glitch mismatch (in the time domain) and saves plots.

Generate the stored frames for validation first. From the SAGE repo root:

    mkdir -p autoencoder_experimentation/datasets
    PYTHONPATH=. python eucaif/glitch_frames/make_glitch_dataset.py eucaif/glitch_frames/sage_analytic_glitches_dense.yaml \\
        --n-frames 10000 --seed 1 --out autoencoder_experimentation/datasets/val.h5 [--device cuda]
    PYTHONPATH=. python eucaif/glitch_frames/make_glitch_dataset.py eucaif/glitch_frames/sage_analytic_glitches_dense.yaml \\
        --n-frames 10000 --seed 2 --out autoencoder_experimentation/datasets/test.h5 [--device cuda]

Then, from autoencoder_experimentation/:

    python inference.py models/unet_f64_best.pth datasets/test.h5 --n-frames 1000       # approach 1
    python inference.py models/tile_unet_f64_best.pth datasets/test.h5 --n-frames 1000  # approach 2

Prints the scores of the model along with plots of the first few frames (saved as PDFs in --plot-dir, default plots/).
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
from model import QTiles, QTransformPairs, UNet, tile_energy
from eucaif.glitch_frames.glitch_frames import StoredGlitchFrames
from sage.dsp.qtransform import QTransform

p = argparse.ArgumentParser()
p.add_argument("checkpoint")
p.add_argument("h5", help="stored frames (HDF5)")
p.add_argument("--n-frames", type=int, default=1000)
p.add_argument("--n-plots", type=int, default=4)
p.add_argument("--plot-dir", default="plots")
args = p.parse_args()

torch.set_grad_enabled(False) # inference only: no gradients anywhere in this script
device = "cuda" if torch.cuda.is_available() else "cpu"

ckpt = torch.load(args.checkpoint, map_location=device)
features, approach = ckpt["features"], ckpt.get("approach", 1) # older checkpoints are all approach 1
channels = 1 if approach == 1 else 2 # 1: tile energy, 2: (real, imag) tiles
model = UNet(in_channels=channels, out_channels=channels, features=features).to(device)
model.load_state_dict(ckpt["model"])
model.eval()

def run_model(inp):
    # convolutions in bf16 on a GPU (half the activation memory); output back to fp32 for the scores
    with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
        return model(inp).float()

frames = StoredGlitchFrames(args.h5)
loader = DataLoader(Subset(frames, range(min(args.n_frames, len(frames)))), batch_size=1, num_workers=4)

# Computing the q transform for the central 4 seconds of the data
fs = round(1 / float(frames.t[1] - frames.t[0])) # sample rate (4096 Hz)
qt = QTransform(fs, len(frames.t), qrange=(45, 45), frange=(10, 1900), logf=True, fbin=256, tbin=896,
                outseg=(frames.frame_slice[0] / fs, frames.frame_slice[1] / fs)).to(device)

os.makedirs(args.plot_dir, exist_ok=True)

freqs = qt.frequencies.cpu().numpy()
t0 = float(frames.t[frames.frame_slice[0]] - frames.t[0]) # frame start in the padded series
times = qt.times.cpu().numpy() - t0 # seconds from the frame start
extent = (times[0], times[-1], len(freqs) - 0.5, -0.5)
tick_f = [f for f in (16, 32, 64, 128, 256, 512, 1024) if freqs[0] <= f <= freqs[-1]]
tick_rows = [len(freqs) - 1 - abs(freqs - f).argmin() for f in tick_f] # row 0 is the highest frequency

def qscan_panel(fig, ax, img, title, label="log(1 + E)", cmap="viridis", vmin=0, vmax=3.3,
                ticks=(0, 0.5, 1, 1.5, 2, 2.5, 3), extend="max"):
    """One Q-transform panel with frequency ticks and a colour bar.
    extend: the colour bar end(s) that show values beyond vmin/vmax in the end colours."""
    im = ax.imshow(img, aspect="auto", extent=extent, cmap=cmap, vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_yticks(tick_rows, [str(f) for f in tick_f])
    ax.set_ylabel("frequency [Hz]")
    cbar = fig.colorbar(im, ax=ax, pad=0.01, extend=extend, ticks=list(ticks))
    cbar.set_label(label, fontsize=11)
    cbar.ax.tick_params(labelsize=10)

if approach == 1:
    mse_model, mse_identity = [], []
    for i, (inp, target) in enumerate(tqdm(QTransformPairs(loader, qt, device))):
        out = run_model(inp)

        # MSE errors for the model outputs vs target and for the input vs target
        mse_model.append((out - target).pow(2).mean().item())
        mse_identity.append((inp - target).pow(2).mean().item()) # "do nothing" baseline

        if i < args.n_plots: # input, output, target and error, as in the notebook
            inp, out, target = inp[0, 0].cpu(), out[0, 0].cpu(), target[0, 0].cpu()
            fig, axes = plt.subplots(4, 1, figsize=(12, 12), constrained_layout=True)
            for ax, title, img in zip(axes, ["input", "model output", "target"], [inp, out, target]):
                qscan_panel(fig, ax, img, title)
            qscan_panel(fig, axes[3], out - target, f"output - target (MSE {mse_model[-1]:.4f})",
                        label="difference in log(1 + E)", cmap="RdBu_r", vmin=-1, vmax=1,
                        ticks=(-1, -0.5, 0, 0.5, 1), extend="both")
            axes[3].set_xlabel("time in frame [s]")
            fig.savefig(f"{args.plot_dir}/frame_{i:04d}.pdf")
            plt.close(fig)

    print(f"{len(mse_model)} frames | MSE model {sum(mse_model) / len(mse_model):.4f} "
          f"| input vs target {sum(mse_identity) / len(mse_identity):.4f}")

else:
    qtiles = QTiles(qt, n_poolings=len(features), row_scale=ckpt["row_scale"].to(device)) # the scale used in training
    frame = slice(*frames.frame_slice) # the central 4 s of the 6 s window
    t_frame = torch.arange(frame.stop - frame.start) / fs # seconds from the frame start

    def relative_error(a, b):
        return ((a - b).norm() / b.norm()).item()

    errors, errors_identity, mismatches = [], [], []
    for i, batch in enumerate(tqdm(loader)):
        x, g = batch["x"].to(device).float(), batch["glitch"].to(device).float()
        n_hat_full = qtiles.inverse(qtiles.to_complex(run_model(qtiles.to_channels(qtiles.tiles(x)))))
        h, g_true = qtiles.in_band(x)[:, frame], qtiles.in_band(g)[:, frame]
        n_true = h - g_true
        n_hat = n_hat_full[:, frame]
        g_hat = h - n_hat

        errors.append(relative_error(n_hat, n_true))
        errors_identity.append(relative_error(h, n_true))
        mismatches.append((1 - (g_hat * g_true).sum() / (g_hat.norm() * g_true.norm())).item())

        if i < args.n_plots: # input, true and estimated background, and the extracted glitch, as in the notebook
            fig, axes = plt.subplots(4, 1, figsize=(12, 12), constrained_layout=True)
            for ax, title, signal in zip(axes, ["input", "true background", "estimated background"], [x, x - g, n_hat_full]):
                qscan_panel(fig, ax, torch.log1p(tile_energy(qt, signal)[0, 0]).cpu(), title)

            axes[3].plot(t_frame, g_true[0].cpu(), "k", lw=2, label="injected glitch")
            axes[3].plot(t_frame, g_hat[0].cpu(), color="tab:orange", lw=2, linestyle=":",
                         label="extracted glitch: h - n_hat") # dotted
            axes[3].set_xlim(t_frame[0], t_frame[-1])
            axes[3].set_title(f"glitch in the time domain (mismatch {100 * mismatches[-1]:.2f}%)")
            axes[3].set_ylabel("whitened strain")
            axes[3].set_xlabel("time in frame [s]")
            axes[3].legend(loc="upper right")
            fig.savefig(f"{args.plot_dir}/tile_frame_{i:04d}.pdf")
            plt.close(fig)

    median = lambda v: torch.tensor(v).median().item()
    print(f"{len(errors)} frames | background relative error: median {100 * median(errors):.2f}% "
          f"(input vs background {100 * median(errors_identity):.2f}%) | glitch mismatch: median {100 * median(mismatches):.2f}%")
