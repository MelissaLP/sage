"""
Simulated detector data with SAGE glitches of known optimal SNR, as frames for Omicron: the first step of
calibrating Omicron's SNR against SAGE's optimal SNR.

SAGE's glitch populations take their SNR distributions from Gravity Spy, whose SNRs are Omicron's
(``eucaif/v2/sage_analytic_glitches.yaml``: "like GWForge we use the index for the optimal SNR"). Running
Omicron, with its O3/O4 production settings, on glitches of known optimal SNR measures how the two relate,
class by class (``match_triggers.py``).

Data
----
- Coloured Gaussian noise of one detector at the production rate (16384 Hz), one ASD: an analytic name, a
  ``.npy`` on a uniform grid from 0 to fs / 2, or a two-column text file (frequency, ASD) such as O3's
  measured L1 sensitivity, LIGO-T2000012 ``aligo_O3actual_L1.txt`` (10-5000 Hz; SAGE interpolates it in log,
  zero below 10 Hz with ``load_asd_txt``, as v2's noise), in frames of ``--frame-duration`` seconds
  separated by ``--gap`` seconds without data: each frame's noise is drawn on its own, so no frame
  boundary lies inside continuous data (pyomicron makes one segment per frame).
- Glitches of every class of a SAGE population config, ``--per-class`` each, interleaved, one every
  ``--spacing`` seconds, at least ``--margin`` seconds from a frame's ends; optimal SNRs log-uniform on
  ``--snr-range`` (not the config's distribution: the calibration needs every SNR equally covered). Each is
  added exactly as ``GlitchPopulation.inject`` adds glitches (``apply``: SNR against the frame's ASD).
  ``--f-low``: the glitch is band-limited above it before its SNR is set, as the training datasets do
  (``glitch_f_low``); without it the SNR also counts what lies below Omicron's 10 Hz. ``--f-high``: low-passed
  below it the same way (gengli's 3rd-order Butterworth): in real LIGO C00 strain the PSD nearly vanishes just below
  8192 Hz, so without it a glitch's content there can carry most of its SNR (run 4's H1 Ringdowns, 25 Dec 2026).
  Note: gengli works at 4096 Hz with lalsuite's white-noise SNR (band to 2048 Hz, ``fhigh`` low-pass optional);
  Antiglitch at 8192 Hz with a smoothed (Hann-windowed) inverse ASD and a flat-PSD matched filter above 15 Hz.
- ``--omicron-target`` (the check of a correction): the log-uniform SNRs are the Omicron SNRs the glitches should
  have, and each is injected at the optimal SNR target / r, with r from its class's ``omicron_ratio`` in the
  config (1 without it). injections.csv then also has ``omicron_snr_target``.

Real noise (``--gaps``, README.md Section 9.2)
----------------------------------------------
With ``--gaps gaps_chunk_<i>.csv`` (select_gaps.py) the noise is real L1 strain instead: for each row, ``STRETCH`` s of
the row's channel (v3's strain, the production triggers' channel: O3 ``L1:GDS-CALIB_STRAIN``, O4
``L1:GDS-CALIB_STRAIN_CLEAN``) around a clean gap (select_gaps.py places it), read from the frames the row lists, with one
glitch of the row's class at the gap's centre. Its SNR is set against the ASD of the stretch's first ANALYSED s, the
median Welch estimate (4 s Hann windows, 50 % overlap) with their real glitches in: a choice, the PSD a search would
estimate there (Omicron estimates its own from the same ANALYSED s, its one chunk; segments.txt lists them). --per-class, --frame-duration,
--gap, --spacing, --margin, --asd and --gps-start are not used. Also written: ``control.lcf``, the paths of the original
frames, for Omicron on the same times without the glitch (run_omicron.py --cache --segments).

Output (``--out-dir``)
----------------------
    frames/<IFO[0]>-<IFO>_SAGE-<gps>-<duration>.gwf   strain, channel ``<IFO>:SAGE-INJ_STRAIN``
    sage.lcf                                           frame cache for omicron-process (--cache-file)
    injections.csv                                     gps, class, optimal snr (and omicron_snr_target), every parameter
    segments.txt                                       the frames' [start, end) GPS

Usage, from the SAGE repo root (in SAGE's CPU image, which writes .gwf with framel):

    apptainer exec sage_cpu_v2.sif env PYTHONPATH=. python3 eucaif/omicron_calibration/make_injections.py \\
        --out-dir omicron_calibration --per-class 300 --asd aligo_O3actual_L1.txt
"""

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from sage.data.noise import GlitchPopulation, load_asd_txt, sample_synthetic_noise

SAMPLE_RATE = 16384.0  # Hz, Omicron's production rate for L1:GDS-CALIB_STRAIN(_CLEAN)
CHANNEL = "SAGE-INJ_STRAIN"
DEFAULT_CONFIG = "eucaif/v2/sage_analytic_glitches.yaml"


def schedule(classes: list, per_class: int, frame_duration: float, spacing: float, margin: float) -> list:
    """Return (frame number, time in the frame, class) of every injection: classes interleaved, evenly spaced."""
    slots = np.arange(margin, frame_duration - margin + 1e-9, spacing)
    names = [classes[i % len(classes)] for i in range(per_class * len(classes))]
    return [(i // len(slots), float(slots[i % len(slots)]), name) for i, name in enumerate(names)]


def log_uniform_snrs(n: int, snr_range: tuple, generator: torch.Generator) -> torch.Tensor:
    """Return n optimal SNRs log-uniform on snr_range."""
    low, high = (math.log(v) for v in snr_range)
    return torch.exp(low + (high - low) * torch.rand(n, generator=generator, dtype=torch.float64))


def frame_events(population: GlitchPopulation, injections: list, detector: str, generator: torch.Generator,
                 snr_range: tuple, omicron_target: bool = False) -> list:
    """Return SAGE events (cls, time, snr, glitch, params) for one frame's injections (time in the frame, class)."""
    events = []
    for name in sorted({cls for _, cls in injections}):
        times = [time for time, cls in injections if cls == name]
        glitches, params = population.sample(name, len(times), generator=generator, dtype=torch.float64)
        params.pop("snr_omicron", None)                     # the config's SNR draws are not used here
        snrs = log_uniform_snrs(len(times), snr_range, generator)
        if omicron_target:                                  # the SNRs are Omicron's: inject the optimal ones
            params["omicron_snr_target"] = snrs.clone()
            snrs = snrs / population.omicron_ratio(name, params)
        values = {key: value.tolist() for key, value in params.items()}
        for i, time in enumerate(times):
            event_params = {key: value[i] for key, value in values.items()}
            event_params["snr"] = float(snrs[i])
            events.append(dict(cls=name, detector=detector, time=time, snr=float(snrs[i]), glitch=glitches[i],
                               params=event_params))
    return events


def load_asd(spec: str):
    """Return an ASD for sample_synthetic_noise: a name as is, a .npy array, or a text file as (freqs, values)."""
    if spec.endswith(".npy"):
        return np.load(spec)
    if spec.endswith((".txt", ".dat")):
        return load_asd_txt(spec)  # zero below its first frequency, as v2's noise
    return spec


def write_frame(path: Path, strain: np.ndarray, gps: float, ifo: str) -> None:
    """Write one frame of strain (.gwf, or .hdf5 to check without a frame library)."""
    from gwpy.timeseries import TimeSeries

    name = f"{ifo}:{CHANNEL}"
    TimeSeries(strain, t0=gps, sample_rate=SAMPLE_RATE, name=name, channel=name).write(str(path))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="SAGE glitch population (its classes)")
    parser.add_argument("--ifo", default="L1")
    parser.add_argument("--asd", default="aLIGOZeroDetHighPower",
                        help="analytic ASD name, a .npy on 0..fs/2, or a two-column text file (frequency, ASD)")
    parser.add_argument("--per-class", type=int, default=300)
    parser.add_argument("--snr-range", type=float, nargs=2, default=(5.0, 200.0))
    parser.add_argument("--f-low", type=float, help="Hz: band-limit the glitches above it before setting their SNR")
    parser.add_argument("--f-high", type=float, help="Hz: low-pass the glitches below it before setting their SNR")
    parser.add_argument("--omicron-target", action="store_true",
                        help="the SNRs are Omicron's targets; inject target / omicron_ratio (the config's)")
    parser.add_argument("--frame-duration", type=float, default=1024.0)
    parser.add_argument("--gap", type=float, default=64.0, help="s without data between frames")
    parser.add_argument("--spacing", type=float, default=16.0, help="s between injections")
    parser.add_argument("--margin", type=float, default=96.0, help="s kept free at each frame end")
    parser.add_argument("--gps-start", type=float, default=1400000000.0, help="a made-up GPS time")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--format", choices=("gwf", "hdf5"), default="gwf", help="hdf5: only to check, no framel")
    parser.add_argument("--gaps", help="real noise: select_gaps.py's gaps_chunk_<i>.csv (one glitch per stretch)")
    return parser.parse_args()


REAL_CHANNEL = "L1:GDS-CALIB_STRAIN"  # v3's O3 strain (dq_data); select_gaps.py's channel column, if any, wins
STRETCH = 224  # s per frame, as select_gaps.py
ANALYSED = 184  # s from the frame's start that Omicron analyses, one chunk (omicron_production.ini, chunk-duration)


def read_stretch(paths: list, start: int, channel: str = REAL_CHANNEL) -> tuple:
    """Return STRETCH s of real strain from ``start`` (float64 tensor) and its first ANALYSED s' median Welch ASD."""
    from gwpy.timeseries import TimeSeries

    data = TimeSeries.read(paths, channel, start=start, end=start + STRETCH)
    # float32 strain (as Virgo's) would make the PSD underflow to 0 (dq_data, a17252b): always work in float64
    data = data.astype("float64")
    if data.sample_rate.value != SAMPLE_RATE:
        raise ValueError(f"{channel} at {data.sample_rate}, expected {SAMPLE_RATE} Hz")
    asd = data.crop(start, start + ANALYSED).asd(fftlength=4, overlap=2, method="median", window="hann")
    return torch.as_tensor(data.value).reshape(1, 1, -1), torch.as_tensor(asd.value)


def write_real_frames(args: argparse.Namespace, population: GlitchPopulation) -> None:
    """Write one frame per row of --gaps: real strain, one glitch at the gap's centre (the module's docstring)."""
    gaps = pd.read_csv(args.gaps)
    out = Path(args.out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)
    rows, cache, segments, originals = [], [], [], set()
    for number, gap in enumerate(gaps.itertuples()):
        paths = gap.frames.split(";")
        channel = getattr(gap, "channel", REAL_CHANNEL)  # select_gaps.py's, per run and detector
        noise, asd = read_stretch(paths, int(gap.start), channel)
        events = frame_events(population, [(gap.centre - gap.start, gap.cls)], args.ifo, generator,
                              tuple(args.snr_range), args.omicron_target)
        strain = population.apply(noise, asd, [events], f_low=args.f_low, f_high=args.f_high).reshape(-1).numpy()
        name = f"{args.ifo[0]}-{args.ifo}_SAGE-{int(gap.start)}-{STRETCH}.{args.format}"
        write_frame(out / "frames" / name, strain, gap.start, args.ifo)
        cache.append(f"file:{(out / 'frames' / name).resolve()}")
        segments.append((gap.start, gap.start + ANALYSED))
        originals.update(paths)
        for e in events:
            rows.append(dict(gps=gap.start + e["time"], frame=number, cls=e["cls"], optimal_snr=e["snr"],
                             gap_start=gap.gap_start, gap_end=gap.gap_end,
                             **{k: v for k, v in e["params"].items() if k != "snr"}))
        print(f"frame {number + 1}/{len(gaps)}: GPS {int(gap.start)}, {gap.cls}", flush=True)
    pd.DataFrame(rows).sort_values("gps").to_csv(out / "injections.csv", index=False)
    (out / "sage.lcf").write_text("\n".join(cache) + "\n")
    (out / "control.lcf").write_text("\n".join(sorted(originals)) + "\n")  # paths, for run_omicron.py --cache
    np.savetxt(out / "segments.txt", np.array(segments), fmt="%.1f", header="start end (GPS)")
    print(f"{len(rows)} glitches in {len(gaps)} frames of {STRETCH} s of real strain")


def main():
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text())
    config["detectors"] = [args.ifo]
    for c in config["classes"].values():                     # rates are not used here: one detector's numbers
        if isinstance(c.get("rate"), dict):
            c["rate"] = c["rate"].get(args.ifo, 0.0)
    population = GlitchPopulation(config, sample_rate=SAMPLE_RATE, f_low=args.f_low)  # f_low caps GaussianBlip's tau
    classes = list(config["classes"])
    if args.gaps:
        write_real_frames(args, population)
        return
    asd_spec = load_asd(args.asd)
    plan = schedule(classes, args.per_class, args.frame_duration, args.spacing, args.margin)
    n_frames = plan[-1][0] + 1
    out = Path(args.out_dir)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    generator = torch.Generator().manual_seed(args.seed)
    rows, cache, segments = [], [], []
    for frame in range(n_frames):
        gps = args.gps_start + frame * (args.frame_duration + args.gap)
        noise, asd = sample_synthetic_noise(args.frame_duration, [asd_spec], detectors=1, batch=1,
                                            sample_rate=SAMPLE_RATE, seed=args.seed * 100003 + frame,
                                            is_asd=True, dtype=torch.float64)
        noise = torch.as_tensor(noise, dtype=torch.float64).reshape(1, 1, -1)
        asd = torch.as_tensor(asd, dtype=torch.float64).reshape(-1)
        injections = [(time, cls) for number, time, cls in plan if number == frame]
        events = frame_events(population, injections, args.ifo, generator, tuple(args.snr_range), args.omicron_target)
        strain = population.apply(noise, asd, [events], f_low=args.f_low).reshape(-1).numpy()
        name = f"{args.ifo[0]}-{args.ifo}_SAGE-{int(gps)}-{int(args.frame_duration)}.{args.format}"
        write_frame(out / "frames" / name, strain, gps, args.ifo)
        cache.append(f"file:{(out / 'frames' / name).resolve()}")
        segments.append((gps, gps + args.frame_duration))
        for e in events:
            rows.append(dict(gps=gps + e["time"], frame=frame, cls=e["cls"], optimal_snr=e["snr"],
                             **{k: v for k, v in e["params"].items() if k != "snr"}))
        print(f"frame {frame + 1}/{n_frames}: GPS {int(gps)}, {len(events)} glitches", flush=True)
    pd.DataFrame(rows).sort_values("gps").to_csv(out / "injections.csv", index=False)
    (out / "sage.lcf").write_text("\n".join(cache) + "\n")
    np.savetxt(out / "segments.txt", np.array(segments), fmt="%.1f", header="start end (GPS)")
    print(f"{len(rows)} glitches in {n_frames} frames of {args.frame_duration:g} s; GPS {segments[0][0]:.0f}-"
          f"{segments[-1][1]:.0f}: --gps for omicron-process")


if __name__ == "__main__":
    main()
