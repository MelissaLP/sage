#!/bin/bash
# One simulated frame through sgnax's Q-transform search, with Omicron's production settings
# (omicron_production.ini: Q 3.3166-150, 10-8192 Hz, mismatch 0.2, SNR threshold 5, 64 s segments overlapping by 4 s).
# Run by the sgnax.sub that launch_sgnax.sh writes, inside the sgnax image, in the job's folder with the frame.
#
#   run_sgnax.sh <frame>     frames are named <obs>-<ifo>_SAGE-<gps>-<duration>.gwf (make_injections.py)
set -euo pipefail

frame=$1
IFS=- read -r obs frame_type gps duration <<< "${frame%.gwf}"
ifo=${frame_type%%_*}
# a LAL cache line (obs, type, start, duration, url), as gw_data_find --lal-cache writes; sgnax wants .cache
echo "$obs $frame_type $gps $duration file://localhost$PWD/$frame" > frame.cache

# sgnax's defaults already match Omicron's, except the threshold (5.5); --cluster-dt 0.1 s is its default
sgnax-qtransform --data-source frames --frame-cache frame.cache --ifo "$ifo" --channel-name "$ifo:SAGE-INJ_STRAIN" \
    --gps-start-time "$gps" --gps-end-time "$((gps + duration))" \
    --frequency-range 10 8192 --q-range 3.3166 150 --mismatch 0.2 --snr-threshold 5 \
    --chunk-duration 64 --chunk-overlap 4 --cluster-dt 0.1 --whiten-sample-rate 16384 \
    --no-progress --output-path "${frame%.gwf}.h5"
