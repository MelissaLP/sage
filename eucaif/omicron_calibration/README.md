# Omicron SNR against SAGE's optimal SNR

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
# 5. each class's omicron_ratio (into sage_dense_omicron.yaml) and the figures of sage/data/noise/OMICRON_SNR.md
python eucaif/omicron_calibration/fit_corrections.py tile_ratio.csv results/calibration.json --out-dir corrections
# 6. the fits, step by step, one figure per class (Omicron_calibration.md); --simulate 0.8 instead draws a toy class
python eucaif/omicron_calibration/fit_steps.py --matched results/matched.csv --out-dir results/fit_steps
```

The check of the corrections: `sage/data/noise/OMICRON_SNR.md`, Section 7.
