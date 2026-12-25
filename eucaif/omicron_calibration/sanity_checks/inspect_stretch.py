"""Plot one run-4 stretch, the SAGE frame against the original strain: raw strain, whitened Q-transform, ASD.

Saves stretch_<ifo>_<start>.png in the current folder. The channel is the set's, in gaps/source.txt.

    python inspect_stretch.py O3_H1 113 1259267411
"""

import argparse

import matplotlib
import matplotlib.pyplot as plt
from gwpy.timeseries import TimeSeries

from common import RUN, STRETCH

matplotlib.use("Agg")
Q_RANGE = (4, 64)  # a choice: Omicron's q-range is 3.3-150, this is the range gwpy plots well
F_RANGE = (10, 2048)  # Hz
ENERGY_MAX = 25  # normalised energy at the top of the colour scale


def read_pair(set_name: str, chunk: int, start: int) -> tuple:
    """Return the SAGE frame and the original strain of one stretch."""
    set_dir = RUN / set_name
    ifo, channel, _ = (set_dir / "gaps/source.txt").read_text().split()
    chunk_dir = set_dir / f"chunk_{chunk}"
    ours = TimeSeries.read(str(chunk_dir / f"frames/{ifo[0]}-{ifo}_SAGE-{start}-{STRETCH}.gwf"),
                           f"{ifo}:SAGE-INJ_STRAIN")
    paths = [line.strip() for line in (chunk_dir / "control.lcf").read_text().splitlines() if line.strip()]
    original = TimeSeries.read(paths, channel, start=start, end=start + STRETCH).astype("float64")
    return ifo, ours, original


def main() -> None:
    """Draw the three rows of panels for both versions of the stretch."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("set")
    parser.add_argument("chunk", type=int)
    parser.add_argument("start", type=int, help="the stretch's start GPS (its frame's name)")
    args = parser.parse_args()
    ifo, ours, original = read_pair(args.set, args.chunk, args.start)
    start, end = args.start, args.start + STRETCH
    figure, axes = plt.subplots(3, 2, figsize=(16, 12))
    for column, (name, data) in enumerate([("SAGE frame (injected)", ours), ("original strain", original)]):
        axes[0, column].plot(data.times.value - start, data.value, lw=0.3)
        axes[0, column].set_title(f"{name}: raw strain")
        axes[0, column].set_xlabel(f"time [s] from GPS {start}")
        # gwpy whitens with the whole stretch's ASD; Omicron whitens each 64 s segment, so this is close, not equal
        qscan = data.q_transform(qrange=Q_RANGE, frange=F_RANGE, outseg=(start + 2, end - 2))
        image = axes[1, column].imshow(qscan.value.T, origin="lower", aspect="auto", vmin=0, vmax=ENERGY_MAX,
                                       extent=[2, STRETCH - 2, F_RANGE[0], F_RANGE[1]])
        axes[1, column].set_yscale("log")
        axes[1, column].set_title(f"{name}: whitened Q-transform (normalised energy)")
        figure.colorbar(image, ax=axes[1, column])
        asd = data.asd(fftlength=4, overlap=2, method="median")
        axes[2, column].loglog(asd.frequencies.value, asd.value)
        axes[2, column].set_xlim(10, 8192)
        axes[2, column].set_title(f"{name}: ASD")
        axes[2, column].set_xlabel("frequency [Hz]")
    figure.tight_layout()
    out = f"stretch_{ifo}_{start}.png"
    figure.savefig(out, dpi=90)
    print("saved", out)


if __name__ == "__main__":
    main()
