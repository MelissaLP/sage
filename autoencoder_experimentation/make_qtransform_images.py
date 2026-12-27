"""
Plain RGB Q-transform images (no axes, no margins) of glitch frames.

As a script: turn a stored glitch-frame file into one PNG per frame.

    python make_qtransform_images.py datasets/val.h5 datasets/val_images

Frame i of the file becomes <out_dir>/<i, 6 digits>.png, so the labels in the HDF5 file still apply.
Time runs left to right over the central frame (the Q-padding is used for the transform, then
dropped); frequency is log-spaced, lowest at the bottom. All images share one fixed colour scale.

As a module: build the same images on the fly, e.g. from ``GlitchFramesOnTheFly`` while training.

    train = GlitchFramesOnTheFly(config, batch_size=32, batches_per_epoch=1000, seed=0)
    loader = DataLoader(train, batch_size=None, num_workers=8)
    imager = QTransformImager.from_frames(train).cuda()
    for batch in loader:
        images = imager(batch["x"].cuda())       # (B, 3, H, W) float in [0, 1], == PNG / 255
"""

import argparse
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))     # the SAGE repo root

from eucaif.glitch_frames.glitch_frames import StoredGlitchFrames
from sage.dsp.qtransform import QTransform


class QTransformImager(nn.Module):
    """Frames (B, L) or (B, 1, L) -> colour-mapped Q-transform images of the central frame.

    ``forward`` gives float (B, 3, H, W) in [0, 1] (model input); ``to_uint8`` gives (B, H, W, 3)
    uint8 (PNG). Both are the same image: ``forward(x) == to_uint8(x).permute(0, 3, 1, 2) / 255``.
    """

    def __init__(self, fs: float, n_samples: int, frame_slice, size=(256, 896), q: float = 45.0,
                 frange=(10.0, 1900.0), vmax: float = 25.5, cmap: str = "viridis"):
        super().__init__()
        height, width = size
        self.vmax = float(vmax)
        self.qt = QTransform(float(fs), int(n_samples), qrange=(q, q), frange=tuple(frange), logf=True,
                             fbin=height, tbin=width, outseg=tuple(s / fs for s in frame_slice))
        lut = matplotlib.colormaps[cmap](np.arange(256), bytes=True)[:, :3]
        self.register_buffer("lut", torch.tensor(lut, dtype=torch.uint8), persistent=False)

    @classmethod
    def from_frames(cls, frames, **kwargs):
        """From a ``GlitchFramesOnTheFly`` or ``StoredGlitchFrames`` (sample rate, length, frame slice)."""
        if len(frames.detectors) != 1:
            raise ValueError(f"expected one detector, got {frames.detectors}")
        attrs = getattr(frames, "attrs", {})
        fs = float(attrs["sample_rate"]) if "sample_rate" in attrs else round(1.0 / float(frames.t[1] - frames.t[0]))
        return cls(fs, len(frames.t), frames.frame_slice, **kwargs)

    def _levels(self, x):
        """Colour-map indices (B, H, W), low frequencies at the bottom."""
        if x.dim() == 3:
            if x.shape[1] != 1:
                raise ValueError(f"expected one detector, got shape {tuple(x.shape)}")
            x = x[:, 0]
        spec = self.qt(x)                                   # (B, n_times, n_freqs), median-normalised
        img = spec.transpose(-1, -2).flip(-2)
        return (img / self.vmax).clamp(0, 1).mul(255).round().long()

    @torch.no_grad()
    def to_uint8(self, x):
        return self.lut[self._levels(x)]

    @torch.no_grad()
    def forward(self, x):
        return self.lut[self._levels(x)].permute(0, 3, 1, 2).float().div_(255)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("h5", help="file written by make_glitch_dataset.py")
    p.add_argument("out_dir", type=Path)
    p.add_argument("--size", type=int, nargs=2, default=(256, 896), metavar=("H", "W"),
                   help="pixels; default 3.5:1 (the time scale of make_glitch_dataset.py --fig for the 4 s frame), divisible by 2^7")
    p.add_argument("--q", type=float, default=45.0)
    p.add_argument("--frange", type=float, nargs=2, default=(10.0, 1900.0), metavar=("LOW", "HIGH"))
    p.add_argument("--vmax", type=float, default=25.5, help="median-normalised energy at the top of the colour map")
    p.add_argument("--cmap", default="viridis")
    p.add_argument("--n-frames", type=int, help="only the first N frames")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = p.parse_args()

    frames = StoredGlitchFrames(args.h5, load_table=False)
    n = min(args.n_frames or len(frames), len(frames))
    try:
        imager = QTransformImager.from_frames(frames, size=args.size, q=args.q, frange=args.frange,
                                              vmax=args.vmax, cmap=args.cmap).to(args.device)
    except ValueError as e:
        raise SystemExit(str(e))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(torch.utils.data.Subset(frames, range(n)), batch_size=args.batch_size, num_workers=4)
    with ThreadPoolExecutor() as pool:
        for batch in loader:
            images = imager.to_uint8(batch["x"].to(args.device)).cpu().numpy()
            paths = [args.out_dir / f"{i:06d}.png" for i in batch["index"].tolist()]
            list(pool.map(lambda image, path: Image.fromarray(image).save(path), images, paths))
            print(f"\r{int(batch['index'][-1]) + 1}/{n}", end="", flush=True)
    print(f"\nwrote {n} images to {args.out_dir}")


if __name__ == "__main__":
    main()
