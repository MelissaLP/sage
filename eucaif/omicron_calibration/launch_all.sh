#!/bin/bash
# The whole calibration in one DAG, from ldas-grid, split into chunks that run in parallel. Each chunk is one job
# (run_chunk.sub): its frames (make_injections.py, its own seed and GPS start), Omicron (run_omicron.py) and sgnax
# (run_sgnax.sh) on them, and each pipeline's triggers packed into one file, all on the execute node; only
# <run>/chunk_<i> comes back (about 0.6 MB). Once every chunk is done, match_triggers.py for each pipeline on all
# chunks together. It submits.
#
#   bash launch_all.sh <run folder> [per class] [chunks] [config] [snr]
#   bash launch_all.sh ~/GANs/omicron_v24 1000 20       # 20 chunks of 50 per class, 14 frames each
#
# snr: "optimal" (default) or "target", the check of a correction: the SNRs drawn are the Omicron SNRs the glitches
# should have, injected at target / the class's omicron_ratio (a config with one, e.g. fit_ratio.py's
# sage_v2_calibration_corrected.yaml), and each pipeline's SNR is matched against the target (match_triggers.py
# --reference omicron_snr_target).
#   bash launch_all.sh ~/GANs/omicron_v24_corrected 1000 20 \
#       eucaif/omicron_calibration/sage_v2_calibration_corrected.yaml target
#
# The run folder must hold the ASD aligo_O3actual_L1.txt; the images ~/sage/sage_cpu.sif and ~/sgnax.sif must exist
# (launch_sgnax.sh for the second).
# out: <run>/run_info.txt (what remakes the frames); <run>/chunk_<i>/{injections.csv, segments.txt, parameters.txt,
# omicron_triggers.h5, sgnax_triggers.h5}; <run>/injections.csv (all chunks), results_omicron, results_sgnax;
# the jobs' logs in <run>/logs, the DAG and its logs in <run>/dag.
set -eo pipefail

RUN=$(cd "${1:?usage: launch_all.sh <run folder> [per class] [chunks] [config] [snr]}" && pwd)
PER_CLASS=${2:-1000}
CHUNKS=${3:-20}
CONFIG=${4:-eucaif/omicron_calibration/sage_v2_calibration.yaml}
SNR=${5:-optimal}
HERE=$(cd "$(dirname "$0")" && pwd)
SAGE=$(cd "$HERE/../.." && pwd)
DAG=$RUN/dag
GPS_START=1400000000  # chunk i starts at GPS_START + i * 1000000, as run_chunk.sub computes from the seed

[ -e "$RUN/aligo_O3actual_L1.txt" ] || { echo "no ASD $RUN/aligo_O3actual_L1.txt"; exit 1; }
[ -e "$SAGE/sage_cpu.sif" ] || { echo "no image $SAGE/sage_cpu.sif"; exit 1; }
[ -e "$HOME/sgnax.sif" ] || { echo "no image ~/sgnax.sif (see launch_sgnax.sh)"; exit 1; }
[ -e "$SAGE/$CONFIG" ] || { echo "no config $SAGE/$CONFIG"; exit 1; }
case "$SNR" in
    optimal) REFERENCE="" ;;
    target) REFERENCE="--reference omicron_snr_target"
            grep -q "omicron_ratio" "$SAGE/$CONFIG" || { echo "target needs a config with omicron_ratio"; exit 1; } ;;
    *) echo "snr must be optimal or target, got $SNR"; exit 1 ;;
esac
[ $((PER_CLASS % CHUNKS)) -eq 0 ] || { echo "per class ($PER_CLASS) must be a multiple of chunks ($CHUNKS)"; exit 1; }
ls -d "$RUN"/chunk_* > /dev/null 2>&1 && { echo "$RUN has chunk_* folders: remove them first"; exit 1; }
PER_CHUNK=$((PER_CLASS / CHUNKS))
mkdir -p "$DAG" "$RUN/logs"

# What remakes the run, as the frames are not kept: SAGE's commit, the arguments, and each chunk's seed and GPS start
{
    echo "sage commit: $(git -C "$SAGE" rev-parse HEAD)$(git -C "$SAGE" diff --quiet HEAD || echo ' (with local changes)')"
    echo "per class: $PER_CLASS; chunks: $CHUNKS ($PER_CHUNK per class each); config: $CONFIG; snr: $SNR"
    echo "make_injections.py --asd aligo_O3actual_L1.txt --per-class $PER_CHUNK --f-low 10 --seed <i>" \
        "--gps-start <gps> $([ "$SNR" = target ] && echo --omicron-target)"
    for ((i = 0; i < CHUNKS; i++)); do echo "chunk_$i: seed $i, gps-start $((GPS_START + i * 1000000))"; done
} > "$RUN/run_info.txt"

# After every chunk: merge the injections, then match each pipeline's triggers (igwn environment)
cat > "$DAG/match.sh" <<EOF
#!/bin/bash
set -eo pipefail
source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
conda activate igwn
cd "$SAGE"
first=\$(ls "$RUN"/chunk_*/injections.csv | head -n 1)
{ head -n 1 "\$first"; for csv in "$RUN"/chunk_*/injections.csv; do tail -n +2 "\$csv"; done; } > "$RUN/injections.csv"
python eucaif/omicron_calibration/match_triggers.py --config "$CONFIG" "$RUN/injections.csv" \\
    "$RUN/chunk_*/omicron_triggers.h5" --out-dir "$RUN/results_omicron" $REFERENCE
python eucaif/omicron_calibration/match_triggers.py --config "$CONFIG" "$RUN/injections.csv" \\
    "$RUN/chunk_*/sgnax_triggers.h5" --out-dir "$RUN/results_sgnax" $REFERENCE
EOF
chmod +x "$DAG/match.sh"

{
    echo "JOB match NOOP"
    echo "SCRIPT POST match $DAG/match.sh"
    for ((i = 0; i < CHUNKS; i++)); do
        echo
        echo "JOB chunk_$i $HERE/run_chunk.sub"
        echo "VARS chunk_$i run=\"$RUN\" per_class=\"$PER_CHUNK\" seed=\"$i\" config=\"$CONFIG\" snr=\"$SNR\""
        echo "RETRY chunk_$i 1"
        echo "PARENT chunk_$i CHILD match"
    done
} > "$DAG/calibration.dag"

cd "$DAG"
condor_submit_dag calibration.dag
echo "$CHUNKS chunks of $PER_CHUNK per class. Follow with: condor_q -dag; tail -f $DAG/calibration.dag.dagman.out"
