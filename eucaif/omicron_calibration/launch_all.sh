#!/bin/bash
# The whole calibration in one DAG, from ldas-grid: the frames (make_injections.sub), then Omicron (launch_omicron.sh,
# as a sub-DAG) and sgnax (launch_sgnax.sh) on them in parallel, then match_triggers.py for each. It submits.
#
#   bash launch_all.sh <run folder> [per class] [config] [disk]
#   bash launch_all.sh ~/GANs/omicron_v24 1000 eucaif/omicron_calibration/sage_v2_calibration.yaml 40GB
#
# The run folder must hold the ASD aligo_O3actual_L1.txt; the sgnax image ~/sgnax.sif must exist (launch_sgnax.sh).
# out: <run>/injections, omicron, sgnax, results_omicron, results_sgnax; the DAG and its logs in <run>/dag.
set -eo pipefail

RUN=$(cd "${1:?usage: launch_all.sh <run folder> [per class] [config] [disk]}" && pwd)
PER_CLASS=${2:-1000}
CONFIG=${3:-eucaif/omicron_calibration/sage_v2_calibration.yaml}
DISK=${4:-40GB}
HERE=$(cd "$(dirname "$0")" && pwd)
SAGE=$(cd "$HERE/../.." && pwd)
DAG=$RUN/dag

[ -e "$RUN/aligo_O3actual_L1.txt" ] || { echo "no ASD $RUN/aligo_O3actual_L1.txt"; exit 1; }
[ -e "$HOME/sgnax.sif" ] || { echo "no image ~/sgnax.sif (see launch_sgnax.sh)"; exit 1; }
[ -e "$SAGE/$CONFIG" ] || { echo "no config $SAGE/$CONFIG"; exit 1; }
[ -e "$RUN/injections" ] && { echo "$RUN/injections exists: remove it first"; exit 1; }
mkdir -p "$RUN/logs" "$DAG" "$RUN/omicron/condor" "$RUN/sgnax"
# placeholders, replaced by prepare.sh, so that DAGMan finds both files when it reads the DAG
echo "# replaced by prepare.sh" > "$RUN/omicron/condor/omicron_all.dag"
echo "# replaced by prepare.sh" > "$RUN/sgnax/sgnax.sub"

# After the frames: write Omicron's DAG (linked to a fixed name) and sgnax's submit file
cat > "$DAG/prepare.sh" <<EOF
#!/bin/bash
set -eo pipefail
bash "$HERE/launch_omicron.sh" "$RUN"
rm -f "$RUN/omicron/condor/omicron_all.dag"
ln -s "\$(ls "$RUN"/omicron/condor/*.dag | grep -v omicron_all.dag | head -n 1)" "$RUN/omicron/condor/omicron_all.dag"
bash "$HERE/launch_sgnax.sh" "$RUN"
EOF

# After both searches: match each pipeline's triggers to the injections (igwn environment)
cat > "$DAG/match.sh" <<EOF
#!/bin/bash
set -eo pipefail
source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
conda activate igwn
cd "$SAGE"
python eucaif/omicron_calibration/match_triggers.py --config "$CONFIG" "$RUN/injections/injections.csv" \\
    "$RUN/omicron/triggers/*/*.h5" --out-dir "$RUN/results_omicron"
python eucaif/omicron_calibration/match_triggers.py --config "$CONFIG" "$RUN/injections/injections.csv" \\
    "$RUN/sgnax/triggers/*.h5" --out-dir "$RUN/results_sgnax"
EOF
chmod +x "$DAG/prepare.sh" "$DAG/match.sh"

cat > "$DAG/calibration.dag" <<EOF
JOB data $HERE/make_injections.sub
VARS data run="$RUN" per_class="$PER_CLASS" config="$CONFIG" disk="$DISK" options="--f-low 10"
SCRIPT POST data $DAG/prepare.sh
RETRY data 1

SUBDAG EXTERNAL omicron $RUN/omicron/condor/omicron_all.dag DIR $RUN/omicron/condor
JOB sgnax $RUN/sgnax/sgnax.sub
RETRY sgnax 2

JOB match NOOP
SCRIPT POST match $DAG/match.sh

PARENT data CHILD omicron sgnax
PARENT omicron sgnax CHILD match
EOF

cd "$DAG"
condor_submit_dag calibration.dag
echo "Follow with: condor_q -dag; tail -f $DAG/calibration.dag.dagman.out"
