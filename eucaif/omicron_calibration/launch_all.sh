#!/bin/bash
# The whole calibration in one DAG, from ldas-grid, split into chunks that run in parallel. Each chunk is a small run
# of its own (<run>/chunk_<i>): its frames (make_injections.sub, its own seed and GPS start), then Omicron
# (launch_omicron.sh, as a sub-DAG) and sgnax (launch_sgnax.sh) on them, then pack_triggers.py packs each pipeline's
# triggers into one file and removes the rest, frames included; once every chunk is done, match_triggers.py for each pipeline on all
# chunks together. It submits.
#
#   bash launch_all.sh <run folder> [per class] [chunks] [config] [disk per chunk]
#   bash launch_all.sh ~/GANs/omicron_v24 1000 20       # 20 chunks of 50 per class, about 15 frames each
#
# The run folder must hold the ASD aligo_O3actual_L1.txt; the sgnax image ~/sgnax.sif must exist (launch_sgnax.sh).
# out: <run>/run_info.txt (what remakes the frames); <run>/chunk_<i>/{injections (no frames),omicron,sgnax},
# omicron_triggers.h5, sgnax_triggers.h5; <run>/injections.csv (all chunks), results_omicron, results_sgnax;
# the DAG and its logs in <run>/dag.
set -eo pipefail

RUN=$(cd "${1:?usage: launch_all.sh <run folder> [per class] [chunks] [config] [disk per chunk]}" && pwd)
PER_CLASS=${2:-1000}
CHUNKS=${3:-20}
CONFIG=${4:-eucaif/omicron_calibration/sage_v2_calibration.yaml}
DISK=${5:-8GB}
HERE=$(cd "$(dirname "$0")" && pwd)
SAGE=$(cd "$HERE/../.." && pwd)
DAG=$RUN/dag
GPS_START=1400000000
CHUNK_GPS_STEP=1000000  # s between chunk starts: far more than a chunk spans, so their frames never overlap

[ -e "$RUN/aligo_O3actual_L1.txt" ] || { echo "no ASD $RUN/aligo_O3actual_L1.txt"; exit 1; }
[ -e "$HOME/sgnax.sif" ] || { echo "no image ~/sgnax.sif (see launch_sgnax.sh)"; exit 1; }
[ -e "$SAGE/$CONFIG" ] || { echo "no config $SAGE/$CONFIG"; exit 1; }
[ $((PER_CLASS % CHUNKS)) -eq 0 ] || { echo "per class ($PER_CLASS) must be a multiple of chunks ($CHUNKS)"; exit 1; }
ls -d "$RUN"/chunk_* > /dev/null 2>&1 && { echo "$RUN has chunk_* folders: remove them first"; exit 1; }
PER_CHUNK=$((PER_CLASS / CHUNKS))
mkdir -p "$DAG"

# What remakes the run, as the frames are removed: SAGE's commit, the arguments, and each chunk's seed and GPS start
{
    echo "sage commit: $(git -C "$SAGE" rev-parse HEAD)$(git -C "$SAGE" diff --quiet HEAD || echo ' (with local changes)')"
    echo "per class: $PER_CLASS; chunks: $CHUNKS ($PER_CHUNK per class each); config: $CONFIG"
    echo "make_injections.py --asd aligo_O3actual_L1.txt --per-class $PER_CHUNK --f-low 10 --seed <i> --gps-start <gps>"
    for ((i = 0; i < CHUNKS; i++)); do echo "chunk_$i: seed $i, gps-start $((GPS_START + i * CHUNK_GPS_STEP))"; done
} > "$RUN/run_info.txt"

# After both searches of every chunk: merge the injections, then match each pipeline's triggers (igwn environment)
cat > "$DAG/match.sh" <<EOF
#!/bin/bash
set -eo pipefail
source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
conda activate igwn
cd "$SAGE"
first=\$(ls "$RUN"/chunk_*/injections/injections.csv | head -n 1)
{ head -n 1 "\$first"; for csv in "$RUN"/chunk_*/injections/injections.csv; do tail -n +2 "\$csv"; done; } \\
    > "$RUN/injections.csv"
python eucaif/omicron_calibration/match_triggers.py --config "$CONFIG" "$RUN/injections.csv" \\
    "$RUN/chunk_*/omicron_triggers.h5" --out-dir "$RUN/results_omicron"
python eucaif/omicron_calibration/match_triggers.py --config "$CONFIG" "$RUN/injections.csv" \\
    "$RUN/chunk_*/sgnax_triggers.h5" --out-dir "$RUN/results_sgnax"
EOF
chmod +x "$DAG/match.sh"
echo "JOB match NOOP" > "$DAG/calibration.dag"
echo "SCRIPT POST match $DAG/match.sh" >> "$DAG/calibration.dag"

for ((i = 0; i < CHUNKS; i++)); do
    CHUNK=$RUN/chunk_$i
    mkdir -p "$CHUNK/logs" "$CHUNK/omicron/condor" "$CHUNK/sgnax"
    cp "$RUN/aligo_O3actual_L1.txt" "$CHUNK/"
    # placeholders, replaced by prepare_<i>.sh, so that DAGMan finds both files when it reads the DAG
    echo "# replaced by prepare_$i.sh" > "$CHUNK/omicron/condor/omicron_all.dag"
    echo "# replaced by prepare_$i.sh" > "$CHUNK/sgnax/sgnax.sub"

    # After the chunk's frames: write its Omicron DAG (linked to a fixed name) and its sgnax submit file
    cat > "$DAG/prepare_$i.sh" <<EOF
#!/bin/bash
set -eo pipefail
bash "$HERE/launch_omicron.sh" "$CHUNK"
rm -f "$CHUNK/omicron/condor/omicron_all.dag"
ln -s "\$(ls "$CHUNK"/omicron/condor/*.dag | grep -v omicron_all.dag | head -n 1)" "$CHUNK/omicron/condor/omicron_all.dag"
bash "$HERE/launch_sgnax.sh" "$CHUNK"
EOF
    # After both searches: one file per pipeline, then pyomicron's per-segment files (ROOT, XML, HDF5, merge/) go
    cat > "$DAG/pack_$i.sh" <<EOF
#!/bin/bash
set -eo pipefail
source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
conda activate igwn
python "$HERE/pack_triggers.py" "$CHUNK/omicron/triggers/*/*.h5" --out "$CHUNK/omicron_triggers.h5" \\
    --delete "$CHUNK/omicron/triggers" "$CHUNK/omicron/merge"
python "$HERE/pack_triggers.py" "$CHUNK/sgnax/triggers/*.h5" --out "$CHUNK/sgnax_triggers.h5" \\
    --delete "$CHUNK/sgnax/triggers"
# the frames too, once both are packed: seed and GPS start (run_info.txt) remake them
rm -rf "$CHUNK/injections/frames"
EOF
    chmod +x "$DAG/prepare_$i.sh" "$DAG/pack_$i.sh"

    cat >> "$DAG/calibration.dag" <<EOF

JOB data_$i $HERE/make_injections.sub
VARS data_$i run="$CHUNK" per_class="$PER_CHUNK" config="$CONFIG" disk="$DISK" options="--f-low 10 --seed $i --gps-start $((GPS_START + i * CHUNK_GPS_STEP))"
SCRIPT POST data_$i $DAG/prepare_$i.sh
RETRY data_$i 1
SUBDAG EXTERNAL omicron_$i $CHUNK/omicron/condor/omicron_all.dag DIR $CHUNK/omicron/condor
JOB sgnax_$i $CHUNK/sgnax/sgnax.sub
RETRY sgnax_$i 2
JOB pack_$i NOOP
SCRIPT POST pack_$i $DAG/pack_$i.sh
PARENT data_$i CHILD omicron_$i sgnax_$i
PARENT omicron_$i sgnax_$i CHILD pack_$i
PARENT pack_$i CHILD match
EOF
done

cd "$DAG"
condor_submit_dag calibration.dag
echo "$CHUNKS chunks of $PER_CHUNK per class. Follow with: condor_q -dag; tail -f $DAG/calibration.dag.dagman.out"
