# Milestones: what to take from aframe

Of aframe's 17 data ideas, SAGE already does 11, partly does 1, has 1 written but unused, and lacks 4. Only one of
them matters for an MDC: continuous strain with injections on a grid. The others would improve training. Checked
on 2026-11-30 against aframe's `dev` branch (`projects/data`, `projects/train/train/data`, `augmentations.py`) and
SAGE's core training (`runs/o3a`, `sage/data`), EuCAIF v1–v3, the injection study, the timeslides and vigilant.

## Milestones

For the MDC:

- [ ] **Continuous strain with injections on a grid.** One injection per waveform duration plus a spacing, none
  within a buffer of the segment's edges, each moved by a small jitter; a fresh set per segment and time shift,
  seeded from both. SAGE always gives each signal its own window, and its MLGWSC-1 benchmark only evaluates such
  data made elsewhere. In aframe: `testing_waveforms`, `calc_segment_injection_times`
  (`projects/data/data/waveforms/`).

For training:

- [ ] **SNR curriculum:** start at high SNR and lower the minimum step by step, to help the network learn quiet
  signals. In aframe: `SnrSampler`, a power law whose minimum decays over `decay_steps`.
- [ ] **Sign flip and time reversal of the strain,** each with probability 0.5: real noise looks the same either
  way. In aframe: `SignalInverter`, `SignalReverser`.
- [ ] **Switch on the incoherent examples:** `sage/data/non_astrophysical.py` already makes them (signal + noise,
  signal + another signal) but is not wired into any training run. In aframe: `ChannelSwapper`, `ChannelMuter`.
- [ ] **Validation views and livetime:** each validation signal at several positions in the window
  (`num_valid_views`, 4), on timeslides of held-out background for a set livetime (`valid_livetime`, 12 h), so
  validation measures what the search will see.

## aframe's ideas and where SAGE does them

"Not found" means a search of SAGE's code found nothing like it.

| Idea | In aframe | In SAGE | In SAGE? |
|---|---|---|---|
| Real strain from data-quality segments, fetched once | `data/fetch`, `data/segments` | core: memory-mapped strain (`sage/data/noise/real_noise.py`); v3: cache and DQ flags (`v3/segments.py`) | yes |
| Background split into training and validation | `train_val_split`: held-out files, a minimum duration | core: `training/validation_noise_files`; v3: train, validation and test by blocks | yes |
| PSD from the data around the window | `psd_length` of data before the kernel | v3: `context_seconds`, `psd.exclude_centre` | yes |
| Signals generated on the fly, on the GPU | `CBCGenerator` (ml4gw) | PyTorch IMRPhenomD, Pv2, XAS, XHM, XP, XPHM | yes |
| Sky position and polarisation drawn per batch, then projected | `sample_extrinsic` | the prior and projection; v3 with the window's real sidereal time | yes |
| Merger at a random time in the window | between `left_pad` and `right_pad` of the kernel | `tc` uniform in 11.0–11.2 s (core); `tc_in_frame` (v3) | yes |
| Signals rescaled to a target SNR against the batch's PSD | `SnrRescaler` | `OptimalSNRRescaler` (core); each window's own PSD (v3) | yes |
| SNR curriculum: the lowest SNR falls during training | `SnrSampler` | a fixed HalfNorm (scale 4, loc 5); loc 6.5 in config v3, changed between runs, not within one | new |
| Sign flip and time reversal of the strain | `SignalInverter`, `SignalReverser` | not found | new |
| Incoherent examples: one detector's data swapped between examples, or zeroed | `ChannelSwapper`, `ChannelMuter` | `sage/data/non_astrophysical.py`, written but not wired into training | parked |
| Validation on timeslides of held-out background, with a set livetime | `valid_livetime`, `valid_stride` | validation on held-out noise windows; timeslides only in the search (`sage/search/timeslides/`) | partly |
| Validation views: the same signal at several positions in the window | `num_valid_views` | not found | new |
| Test injections on a grid along continuous strain, a fresh set per time shift | `testing_waveforms`, `calc_segment_injection_times` | one signal per window everywhere | new |
| SNR cut, rejected draws kept for sensitive volume and p_astro | `rejection_sample`, `rejected_file`, `p_astro` | differently: no cut, every injection of the population is scored; volume and p_astro plots in `sage/plotting/search/` | yes |
| Each job seeded from its own index | `seed_worker(start, end, shifts, seed)` | `SeedSequence([seed, epoch, index])` per batch (v2) | yes |
| Parallel jobs, then merged | snakemake rules, `aggregate_waveforms.py` | `vigilant/` (`prep.sub`, `merge.sub`) | yes |
| Signals kept apart from the noise | `InterferometerResponseSet` | on the fly, summed only at batch time; v3 returns the whitened BBH and glitches alone as targets | yes |

## The MDC in SAGE

Will Benoit's waveform setup (`/home/william.benoit/melissa_waveform_generation` on CIT) runs aframe's
`training_waveforms` step as HTCondor jobs: bare h+ and h× from a Bilby prior with LALSimulation, in aframe's
`ledger` format. It needs aframe's image, an aframe checkout and edits to hard-coded paths, and does nothing after
the signals. Too rigid to build an MDC on.

Instead: one SAGE job per data segment and time shift, on this branch. Each draws, generates, projects, scales to
the SNR against that segment's PSD and places the signals on the grid. The deliverables are standard: the strain
as frames or HDF5, and one injection table with every parameter, time, shift and per-detector SNR. LALSimulation
is needed only for approximants SAGE lacks, such as SEOBNR.

Open questions:

- Windows or continuous strain? Only continuous strain needs the grid.
- Which approximants? If SAGE's six are enough, LALSimulation is not needed.
- Real or Gaussian noise; which detectors, which observing run, how many days?
- Glitches in the data, and of which classes?
- Strain as frames or HDF5; the injection table as HDF5 or LIGO-LW XML?
- The prior, the SNR range, and the spacing between injections.
- Where it is hosted (OSDF staging?) and how large it may be.
