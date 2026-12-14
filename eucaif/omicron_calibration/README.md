# Omicron SNR against SAGE's optimal SNR

## Noise spectrum

The calibration and check runs, and `tile_ratio.py`, use **L1's O3 amplitude spectral density** (ASD), LIGO-T2000012,
`aligo_O3actual_L1.txt` (downloaded below):

- two columns, frequency (Hz) and ASD (strain/√Hz), from 10 to 5000 Hz every 0.25 Hz (19 961 points); at 10 Hz the
  ASD is 3.6×10⁻²⁰, and it falls to 2.0×10⁻²⁰ by 10.25 Hz (the seismic wall);
- `make_injections.py --asd` passes it to SAGE as a `(frequencies, values)` pair. SAGE interpolates it log-linearly
  onto the frame's grid and **holds it constant beyond its ends** (`white_noise._interp_log`): below 10 Hz at its 10 Hz
  value, above 5000 Hz at its 5000 Hz value. It is not zeroed below 10 Hz, because SAGE uses a spectrum the user
  supplies as given;
- the same ASD colours the noise, sets each glitch's optimal SNR ($\rho^2 = 4\int |\tilde g|^2/S_n df$) and whitens
  the glitches in `tile_ratio.py`.

So below 10 Hz the noise is as low as at 10 Hz, much lower than a real detector's. A glitch's energy there counts in
$\rho$ unless `--f-low 10` removes it first. That is the origin of GaussianBlip's low group
(`OMICRON_SNR.md`, Section 5.2).

**Not the same spectrum as SAGE's datasets:** `sage_analytic_glitches_dense.yaml` (and `sage_dense_omicron.yaml`) use
the analytic `aLIGOZeroDetHighPower`, which SAGE zeroes below 10 Hz, together with `glitch_f_low: 10`. The run
overrides it with `--asd`. Since r depends on the spectrum through the whitening, the corrections hold for L1's O3
spectrum (`OMICRON_SNR.md`, Limitations 5).

## Running it

On `ldas-grid` (Livingston: the CIT jobs stayed on hold), with SAGE's `eucaif` branch in `~/sage`:

```
mkdir -p ~/GANs/omicron_calibration/logs
curl -fL -o ~/GANs/omicron_calibration/aligo_O3actual_L1.txt https://dcc.ligo.org/public/0165/T2000012/001/aligo_O3actual_L1.txt
cd ~/sage/eucaif/omicron_calibration

# 1. simulated frames (start with per_class=10, then 300 in a new folder)
condor_submit run=$HOME/GANs/omicron_calibration per_class=10 make_injections.sub

# 2. Omicron: prepares the DAG and prints the command that submits it
bash launch_omicron.sh ~/GANs/omicron_calibration

# 3. match the triggers (igwn environment)
bash -c 'source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh; conda activate igwn; cd ~/sage; R=~/GANs/omicron_calibration; python eucaif/omicron_calibration/match_triggers.py --config eucaif/glitch_frames/sage_analytic_glitches_dense.yaml $R/injections/injections.csv "$R/omicron/triggers/*/*.h5" --out-dir $R/results'
```

Then, on any machine with SAGE (`corrections/` keeps the inputs and outputs of the last fit):

```
# 4. r predicted by one ideal tile, with and without the 10 Hz cut (~1 h on a laptop for 60 per class)
python eucaif/omicron_calibration/tile_ratio.py --config eucaif/glitch_frames/sage_analytic_glitches_dense.yaml --asd aligo_O3actual_L1.txt --per-class 60 --out tile_ratio.csv
# 5. each class's omicron_ratio (into sage_dense_omicron.yaml) and the figures of OMICRON_SNR.md
python eucaif/omicron_calibration/fit_corrections.py tile_ratio.csv results/calibration.json --out-dir corrections
# 6. the fits, step by step, one figure per class (Omicron_calibration.md); --simulate 0.8 instead draws a toy class
python eucaif/omicron_calibration/fit_steps.py --matched results/matched.csv --out-dir results/fit_steps
```

The check of the corrections: `OMICRON_SNR.md`, Section 7.

## The calibration of eucaif v2.4 (Omicron and sgnax)

v2.4's own glitches (`sage_v2_calibration.yaml`: v2's population plus SineGaussian, the reference class, and five
classes of sets of scattered-light arches, `../../sage/data/noise/ANALYTIC_GLITCHES.md`) on L1's O3 noise, cut at
10 Hz before the SNR is set, as v2.4 makes them. Because the cut is the data's, Omicron measures r
directly. sgnax, the successor of SNAX, analyses the same frames; its Q-transform search has Omicron's tiles and SNR
definition, so the two can be compared glitch by glitch. On `ldas-grid`, after `cd ~/sage && git pull`:

```
mkdir -p ~/GANs/omicron_v24/logs && cp ~/GANs/omicron_calibration/aligo_O3actual_L1.txt ~/GANs/omicron_v24/
cd ~/sage/eucaif/omicron_calibration

# 1. frames: 14 classes x 1000 (about 220 frames of 1024 s, 3-4 h)
condor_submit run=$HOME/GANs/omicron_v24 per_class=1000 disk=40GB config=eucaif/omicron_calibration/sage_v2_calibration.yaml "options=--f-low 10" make_injections.sub

# 2a. Omicron
bash launch_omicron.sh ~/GANs/omicron_v24

# 2b. sgnax: once, the image; then one frame to try, then all
apptainer build ~/sgnax.sif docker://containers.ligo.org/detchar/sgn-dq/sgnax:main
bash launch_sgnax.sh ~/GANs/omicron_v24

# 3. match each (igwn environment); then plot_fits.py, fit_steps.py and recovery.py on each results folder
bash -c 'source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh; conda activate igwn; cd ~/sage; R=~/GANs/omicron_v24; C=eucaif/omicron_calibration/sage_v2_calibration.yaml; python eucaif/omicron_calibration/match_triggers.py --config $C $R/injections/injections.csv "$R/omicron/triggers/*/*.h5" --out-dir $R/results_omicron && python eucaif/omicron_calibration/match_triggers.py --config $C $R/injections/injections.csv "$R/sgnax/triggers/*.h5" --out-dir $R/results_sgnax'
```

All of it in one DAG, split into chunks that run in parallel (each: frames, then Omicron and sgnax; then the matching on
all), from `~/sage`: `bash eucaif/omicron_calibration/launch_all.sh ~/GANs/omicron_v24 1000 20` (20 chunks of 50 per
class); follow it with `condor_q -dag`.

Reproducibility: once a chunk's triggers are packed (one file per pipeline), its frames are removed. Chunk $i$ is
`make_injections.py --per-class <per class / chunks> --f-low 10 --seed i --gps-start 1400000000 + i x 1000000`, with
the noise of frame $k$ seeded by `seed x 100003 + k`, so the same SAGE commit and image (sage_cpu.sif) remake it; `run_info.txt` in the
run folder records the commit and every chunk's seed and GPS start, and `injections.csv` every glitch's parameters.

```mermaid
flowchart TD
    L["launch_all.sh: checks, placeholders, writes and submits dag/calibration.dag"] --> D0 & D1 & DN
    subgraph C0["chunk_0 (seed 0)"]
        D0["data_0: make_injections.sub<br/>14 classes x 50, about 15 frames"]
        D0 -- "POST prepare_0.sh" --> O0["omicron_0: sub-DAG"] & S0["sgnax_0: one job per frame"]
        O0 & S0 --> P0["pack_0: POST pack_triggers.py<br/>one file per pipeline, removes the rest and the frames"]
    end
    subgraph C1["chunk_1 (seed 1)"]
        D1["data_1"] -- "POST prepare_1.sh" --> O1["omicron_1"] & S1["sgnax_1"] --> P1["pack_1"]
    end
    subgraph CN["... chunk_19"]
        DN["data_19"] -- "POST prepare_19.sh" --> ON["omicron_19"] & SN["sgnax_19"] --> PN["pack_19"]
    end
    P0 & P1 & PN --> M["match: POST match.sh<br/>merges the chunks' injections.csv, match_triggers.py per pipeline<br/>out: results_omicron, results_sgnax"]
```

Injection recovery as in the sgnax paper's Figs. 4-5 (SNR, frequency, found and missed, time residual), one figure
per class: `python eucaif/omicron_calibration/recovery.py $R/results_sgnax/matched.csv --pipeline sgnax
--out-dir $R/results_sgnax/recovery` (and `--pipeline Omicron` on `results_omicron`).
The two overlaid in the same panels, one figure per class: `python eucaif/omicron_calibration/recovery.py
$R/results_omicron/matched.csv $R/results_sgnax/matched.csv --pipeline Omicron sgnax --out-dir $R/results_compare`.

Then the corrections, measured with the cut: `fit_corrections.py tile_ratio.csv results_omicron/calibration.json
--calibration-f-low 10 --f-low 10 --out-dir corrections_v24`, with `tile_ratio.py --config sage_v2_calibration.yaml
--asd eucaif/v2/asd/aligo_O3actual_L1.txt --f-low 10`.
