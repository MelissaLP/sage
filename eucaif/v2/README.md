# EuCAIF dataset v2: noise, BBH signals and glitches, on the fly

Whitened H1/L1 strain that mixes stationary Gaussian noise, binary-black-hole signals (exactly v1's
prior, waveform model, projection and whitening; see `../v1/README.md`) and **analytic glitches
with O3a rates**, for training on the fly. The network can take the **time series**, a **Q-scan**
(gwpy-exact) or SAGE's **invertible Q-transform tiles** as input. Everything is set in one file,
`eucaif/v2/eucaif_v2.yaml`.

Run from the SAGE repo root with `PYTHONPATH=.`, with Python >= 3.10, PyCBC (analytic ASDs) and h5py:
`conda env create -f eucaif/environment.yml` builds such an environment.

## What changes from v1

| | v1 | v2 |
|---|---|---|
| Content | noise, or noise + BBH (50 / 50) | the same, plus glitches in both classes |
| Glitches | none | Blip, Tomte, Blip_Low_Frequency, Koi_Fish, Scattered_Light (analytic), O3a class mix; plus one non-physical (McGAN) glitch per frame and detector |
| Stored window | 2 s | 4 s: 1 s + **2 s frame** + 1 s, so Q-transforms can be cut to the frame |
| `tc` | from the window start, in [0.5, 1.5] s | from the stored window start, in [1.5, 2.5] s (the same place in the frame) |
| Targets | label, BBH parameters, SNR | also the whitened glitches and the whitened BBH alone, per detector |
| Use | fixed HDF5 file | on the fly for training; fixed HDF5 files for validation / test |

With `glitches.probability: 0` and `nonphysical_glitches.probability: 0` the examples are v1's
(the generator reproduces v1 bit for bit with glitches off).

![EuCAIF v2 example](figures/eucaif_v2_example.png)

A noise-only and a BBH example (network SNR 20.0), H1 and L1: Q-scans of the 2 s frame (top) and the
whitened time series (bottom). Orange: O3a glitches, violet: the non-physical McGAN glitch, blue:
the BBH (dashed: merger time); each glitch is labelled with its class and SNR. Note that the Q-scan
picks its Q per detector (gwpy's behaviour), so H1 and L1 can differ. Made, with timings, by
`python3 eucaif/v2/example_eucaif_v2.py --timing`.

## The config (`eucaif/v2/eucaif_v2.yaml`)

- `data`: detectors and ASDs (since v2.4 the measured O3 curves of H1 and L1, LIGO-T2000012, in `asd/`; see
  "Noise spectra" below), sample rate (2048 Hz), frame length (2 s), `q_padding` (1 s on each
  side, for the Q-transform; the transform is circular, so the padding absorbs its wrap-around),
  `signal_padding` (4 s generated on each side for the BBH inspiral and the whitening), whitening.
- `signal`: v1's prior (`sage_eucaif_waveform.yaml`), with `tc` moved into the frame
  (`tc_in_frame`), and optional SNR rescaling (`snr_range`; `null` keeps v1's physical distances,
  network SNR median ~9 with v2.3's design noise, lower with v2.4's O3 noise).
- `glitches`: the population file (`sage_analytic_glitches.yaml`), the fraction of
  (example, detector) pairs with glitches (`probability`, 0.5), how many when present
  (`per_window`, 1-3), and their low-frequency cut. Glitches are independent in H1 and L1
  (no coherence), BBH signals are coherent.
- `nonphysical_glitches`: McGAN's training shapes (ringdown, white-noise burst, Gaussian blip),
  which are **not real glitch classes** and are added on purpose, as extra varied transients:
  exactly one per (example, detector) (`per_window: [1, 1]`, `probability: 1.0`), the class drawn
  uniformly, with the **Blip's SNR distribution** (5-200, index 2.3; `snr_like: Blip`), drawn
  independently of the O3a glitches. In the glitch table and `glitch_classes` they come after the
  O3a classes.
- `qtransform`: Q-scan grid (Q 4-64, 15-1000 Hz, 256 x 256 over the frame) and the Q-planes for
  invertible tiles (5.7 and 45.3).

## Where the glitch rates come from

`sage_analytic_glitches.yaml` follows **GWForge** (Koustav Chandra et al.,
https://github.com/koustavchandra/gwforge, MIT): its configuration format, its Blip and Tomte
classes and ranges, and its way of setting rates. GWForge motivates its numbers on the public
Gravity Spy O3a tables; we took that recipe and applied it to all our classes:

- Gravity Spy O3a classifications ([Zenodo 5649212](https://zenodo.org/records/5649212),
  doi:10.5281/zenodo.5649212, CC BY 4.0; Glanzer et al. 2023, Class. Quantum Grav. 40 065004,
  [doi:10.1088/1361-6382/acb633](https://doi.org/10.1088/1361-6382/acb633)) with `ml_confidence >= 0.9`;
- rate = count / GWOSC O3a observing time (DATA segments: 3116 h at H1, 3321 h at L1);
- frequency ranges from the 5-95 % quantiles of Omicron's peak frequency, and the SNR power-law
  index from a maximum-likelihood fit to Omicron SNRs above 7.5 (used, as in GWForge, for the
  optimal SNR on 5-200).

`python3 eucaif/v2/gravityspy_o3a_rates.py --data-dir gravityspy_o3a` downloads the tables (~230 MB)
and recomputes everything; it reproduces GWForge's published Blip and Tomte numbers.

| Class (model) | H1 / hour | L1 / hour | Peak frequency | SNR index |
|---|---|---|---|---|
| Blip (Antiglitch) | 1.30 | 0.66 | 93-630 Hz | 2.3 |
| Tomte (Antiglitch) | 0.22 | 6.28 | 32-61 Hz | 2.2-2.4 |
| Blip_Low_Frequency (Antiglitch) | 0.45 | 2.50 | 38-125 Hz | 4.8 |
| Koi_Fish (Antiglitch) | 2.28 | 1.43 | 32-412 Hz | 1.35 |
| Scattered_Light (ArchEnemy arches: harmonics and trains, since v2.4) | 3.03 | 1.90 | 18-38 Hz | 2.4 |

The Antiglitch classes are ported from the [Antiglitch repository](https://github.com/andrew-lundgren/antiglitch)
(A. Lundgren, MIT; [arXiv:2309.06594](https://arxiv.org/abs/2309.06594)): its glitch model, in torch, with
the 5th-95th percentiles of its fits to O3 glitches as parameter ranges (`antiglitch_glitch` in
`sage/data/noise/analytic_glitches.py`).
The release `eucaif-dataset-v2.0` used GWForge's sine-Gaussians for Blip, Tomte and Blip_Low_Frequency,
and had no Koi_Fish; `eucaif-dataset-v2.1` uses Antiglitch for all four.

In the dense mode used here (`per_window`), these rates set the **class mix per detector**: L1 gets
mostly Tomtes, H1 mostly scattered light. Not modelled (no analytic shape): Fast_Scattering
(7.6 / h at L1), Low_Frequency_Burst (5.8 / h at H1), Whistle, Extremely_Loud.

## Training on the fly

The DataLoader workers are CPU processes: they generate the whitened stored windows `x` in parallel with
training. Model inputs are computed afterwards, in the main process, on the GPU. CUDA should not be used inside
workers: forked processes cannot initialise it, and spawned ones each take their own GPU context and memory.

```python
from torch.utils.data import DataLoader
from eucaif.v2.eucaif_v2 import EucaifV2OnTheFly, QTransforms

train = EucaifV2OnTheFly("eucaif/v2/eucaif_v2.yaml", batch_size=64, batches_per_epoch=1000, seed=0)
loader = DataLoader(train, batch_size=None, num_workers=8,       # items are whole, shuffled batches
                    pin_memory=True)                              # faster copies to the GPU
qt = QTransforms("eucaif/v2/eucaif_v2.yaml", device="cuda")         # Q-transforms on the GPU

for epoch in range(n_epochs):
    train.set_epoch(epoch)                                        # fresh examples every epoch
    for batch in loader:
        x = batch["x"].cuda(non_blocking=True)                    # (B, 2, 8192): H1, L1 stored window
        y = batch["y"].cuda()                                     # 1: BBH present
        inp = qt.inputs(x, ["timeseries", "qscan"])               # any of timeseries, qscan, tiles
        ...
```

| Input | Shape | What |
|---|---|---|
| `timeseries` (`qt.frame(x)`) | (B, 2, 4096) | whitened time series of the 2 s frame |
| `qscan` (`qt.qscan(x)`) | (B, 2, 256, 256) | gwpy-exact Q-scan image of the frame (time × frequency) |
| `tiles` (`qt.tiles(x)`) | {5.7: (B, 2, 22, 8192), 45.3: (B, 2, 183, 1024)} complex | invertible Q-tiles, one entry per Q |

The Q-scan and tile settings are in the YAML's `qtransform` section.

![EuCAIF v2 model inputs](figures/eucaif_v2_model_inputs.png)

The `timeseries` and `qscan` inputs of a noise-only and a BBH example (network SNR 20.5), H1 and L1, with the
injected BBH (blue) and glitches (orange) whitened alone on the time series. Made by
`python eucaif/examples/example_model_inputs.py v2 --out eucaif/v2/figures/eucaif_v2_model_inputs.png`.

- Each item also has `glitch` and `signal` (whitened, per detector: denoising / glitch-removal
  targets), `n_glitches` (B, 2), `snr` and `tc` (NaN for noise-only examples).
- Batch *i* of epoch *e* is fully determined by `(seed, e, i)` (noise, glitches, BBH parameters and
  projection), whatever the number of workers.
- Speed: ~180 examples/s (5.7 ms each) per single-threaded CPU process for generation. Q-transforms
  also run on the CPU (`QTransforms(..., device="cpu")`), but slower: ~0.4 s for a Q-scan of 64 examples.
- `qt.qscan` is gwpy's Q-scan (one Q per example and detector, median-normalised), computed on the
  stored window and output on the frame only. `qt.tiles` are invertible: `qt.inverse(tiles[q], q)`
  returns the time series (then `qt.frame`), so a network can work in the Q domain and be trained
  with a time-domain loss.

## Fixed validation and test sets

Generate them once, from a clean checkout of the tagged release, with different seeds:

```bash
python3 eucaif/v2/eucaif_v2.py eucaif/v2/eucaif_v2.yaml --fig v2_check.png                # checks + figure only
python3 eucaif/v2/eucaif_v2.py eucaif/v2/eucaif_v2.yaml --n-per-class 5000 --seed 1 --out eucaif_v2_val.h5
python3 eucaif/v2/eucaif_v2.py eucaif/v2/eucaif_v2.yaml --n-per-class 5000 --seed 2 --out eucaif_v2_test.h5
```

The checks print the whitened-noise standard deviation (~1), the BBH SNR median, the fraction of
(example, detector) pairs with glitches and the classes drawn; the figure shows a noise-only, a
noise + glitch, a BBH and a BBH + glitch example as Q-scans and time series. Use seeds for the
training run that differ from the stored sets.

File layout: v1's (`x`, `t`, `metadata/*`; see `../v1/README.md`) with `x` of shape (N, 2, 8192)
and `tc` from the stored-window start, plus:

```
glitch              (N, 2, 8192)  whitened glitches alone (zeros where none)
n_glitches          (N, 2)        glitches per example and detector
glitches/example    one row per glitch: example index, detector index, class index (attrs glitch_classes),
glitches/...        time (s from the stored-window start), snr, snr_in_frame and frame_fraction (the
                    SNR inside the 2 s frame and the share of SNR^2 there; files written after
                    v2.3 only), and the generator parameters
attrs               v1's, plus eucaif_v2_config (the full YAML), frame_slice, glitch_population,
                    dataset_version = "eucaif v2.4" ("eucaif v2.3" / "eucaif v2.2" / "eucaif v2.1" / "eucaif v2" in older files)
```

About 0.13 MB per example in float32 (strain and glitches): 10,000 examples are ~1.3 GB.

To check a file, or look at one example, use `eucaif/inspect_dataset.py` (works on v1, v2 and glitch-frame files):

```bash
python eucaif/inspect_dataset.py summary FILE          # provenance, size, classes, SNRs, glitch classes
python eucaif/inspect_dataset.py check FILE            # consistency checks; exit code 1 if one fails
python eucaif/inspect_dataset.py example FILE 12 --fig ex12.png   # labels, glitches, time series + Q-scan
```

## Noise spectra (since v2.4)

`data.asd` takes, per detector, an analytic name (`sage.data.noise.available_asds`) or a two-column text file
(frequency, ASD) relative to the config. v2.4 uses the measured O3 sensitivities of LIGO-T2000012,
`asd/aligo_O3actual_H1.txt` and `asd/aligo_O3actual_L1.txt` (10–5000 Hz every 0.25 Hz):

- **Why the measured curves:** the glitch SNRs come from Gravity Spy's O3a, which Omicron measured against that
  noise. PyCBC's only O3 curve by name, `aLIGOO3LowT1800545`, is a 2018 projection, the same for H1 and L1: close
  to L1 above 30 Hz, but 10–1000 times lower than the measured noise between 10 and 25 Hz, where low-frequency
  glitches live.
- **Below 10 Hz the ASD is zero** (`sage.data.noise.load_asd_txt`): no noise, and no SNR counted there. Without it,
  SAGE would hold the 10 Hz value down to 0 Hz, a detector far quieter than a real one, and a glitch's energy below
  10 Hz would count in its optimal SNR (`eucaif/omicron_calibration/OMICRON_SNR.md`).
- **10 Hz everywhere:** whitening high-pass, glitch cut (`glitches.f_low`) and Q-transform range start at 10 Hz
  (15 Hz until v2.3). The BBH SNR still starts at 20 Hz (`signal_low_frequency_cutoff`).
- **GaussianBlip** keeps McGAN's tau range in the population file, but SAGE caps it at 1 / (pi f_low) = 32 ms
  (`gaussian_blip`'s `f_low`): wider pulses have almost all their energy below 10 Hz and, cut there, become a
  ringing line instead of a blip.

## Reproducibility and version

Data are determined by the code version, the config, the seed and the command, all stored in the
file. Cite a tagged release of https://github.com/MelissaLP/sage and generate published files from a
clean checkout of it, so `sage_version` in the file is the tag. Each release regenerates from its tag:

| Release | Changes |
|---|---|
| `eucaif-dataset-v2.0` | GWForge sine-Gaussians for Blip, Tomte, Blip_Low_Frequency; no Koi_Fish |
| `eucaif-dataset-v2.1` | Antiglitch for Blip, Tomte, Blip_Low_Frequency and Koi_Fish |
| `eucaif-dataset-v2.2` | SAGE `main` merged: BBH waveforms from its IMRPhenomPv2 (LAL's time correction, tc and taper conventions) and PyCBC's chirp-distance convention (distances ~1.3% lower, SNRs ~1.3% higher); whitening as gwpy >= 4 (5e-4 from v2.1's gwpy-3 whitening). Glitches and noise as v2.1 apart from the whitening change. Generation ~20% slower. |
| v2.3 (tag `eucaif-dataset-v2.3`) | analytic glitches injected as **strain** (as Antiglitch, ArchEnemy and McGAN define them), not as whitened shapes: whitened, their power moves to where the detector is most sensitive (an Antiglitch Blip with f0 = 12 Hz now peaks near 60 Hz, as in Antiglitch's fits). Same classes, times and SNRs; BBH and noise as v2.2. |
| `eucaif-dataset-v2.4` | the measured O3 noise of H1 and L1 (LIGO-T2000012) instead of `aLIGOZeroDetHighPower`, zero below 10 Hz; whitening, glitch cut and Q-transforms from 10 Hz (were 15 Hz); GaussianBlip's tau capped at 32 ms; ScatteredLight as the full stack of harmonics from the fundamental (12-60 Hz) and trains of arches, numbers from ArchEnemy (`sage/data/noise/ANALYTIC_GLITCHES.md`, section 4.6), was one arch at 18.5-38 Hz. Everything changes: O3 noise is louder than the design curve, so the BBH signals, at physical distances, have lower SNRs. |

Same seeds therefore give different BBH examples in v2.1 and v2.2, and different glitch shapes (same
classes, times and SNRs) in v2.2 and v2.3; noise-only examples without glitches differ only by the whitening change.

## Caveats

- Idealised noise (one measured O3 PSD per detector, stationary, Gaussian; v2.3: one analytic PSD) and idealised
  whitening (exact ASD), as v1.
- Glitches are analytic shapes with realistic rates and frequency ranges, not real glitches; several
  frequent O3a classes are missing (see above).
- Gravity Spy SNRs are Omicron SNRs above 7.5; the SNR indices are applied to the optimal SNR on
  5-200, as GWForge does.
- Glitches sit anywhere in the stored window, so some are partly or fully outside the 2 s frame.
