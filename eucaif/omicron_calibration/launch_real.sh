#!/bin/bash
# The real-noise calibration (README.md, Section 9.2) as one flat DAG on the IGWN pool at CIT, from ldas-osg. Run
# select_gaps.py first: it writes <run>/gaps/gaps_chunk_<i>.csv. Per chunk i:
#
#   FRAMES_i (SAGE's image) --> OMICRON_i (igwn env; also the control) --+
#                          \--> SGNAX_i   (sgnax's image) ---------------+--> MATCH (once, every chunk)
#
# The frames (~11 GB a chunk) and every chunk's files stay in /scratch/melissa.lopez/calibration/<name> (purged after
# 30 days); MATCH writes what the plots need into ~/GANs/omicron_calibration/<name>. It does not submit: it prints
# the command.
#
#   bash launch_real.sh <name> [chunks] [config] [O3|O4]   (the run select_gaps.py was given, for the control)
#   bash launch_real.sh run4_real 20 eucaif/omicron_calibration/sage_v2_calibration_corrected.yaml O3
set -eo pipefail

NAME=${1:?usage: launch_real.sh <name> [chunks] [config] [O3|O4]}
CHUNKS=${2:-20}
CONFIG=${3:-eucaif/omicron_calibration/sage_v2_calibration_corrected.yaml}
SAGE=$HOME/sage
HERE=$SAGE/eucaif/omicron_calibration
RUN=/scratch/melissa.lopez/calibration/$NAME
RESULTS=$HOME/GANs/omicron_calibration/$NAME
CONFIG_NAME=$(basename "$CONFIG")
case "${4:-O3}" in
    O3) CONTROL_INI=omicron_production_c00.ini ;;
    O4) CONTROL_INI=omicron_production_o4.ini ;;
    *) echo "the run must be O3 or O4"; exit 1 ;;
esac
MAX_FRAMES=10  # FRAMES nodes at once: each fetches SAGE's image and reads 700 stretches from /ceph

[ -e "$RUN/gaps/gaps_chunk_0.csv" ] || { echo "no $RUN/gaps: run select_gaps.py first"; exit 1; }
mkdir -p "$RUN/logs" "$RESULTS"
DAG=$RUN/real.dag
echo "# real-noise calibration $NAME, $CHUNKS chunks, $CONFIG, control $CONTROL_INI; made by launch_real.sh" > "$DAG"

match_inputs="$HERE/match_triggers.py, $HERE/pack_triggers.py, $SAGE/$CONFIG"
chunk_nodes=""
for ((i = 0; i < CHUNKS; i++)); do
    chunk=$RUN/chunk_$i
    cat >> "$DAG" << EOF
JOB FRAMES_$i $HERE/real.sub
VARS FRAMES_$i stage="frames" args="$i $i $CONFIG_NAME" container="sage_cpu_v2.sif" dir="$RUN" logs="$RUN/logs"
VARS FRAMES_$i inputs="$SAGE/sage, $HERE/make_injections.py, $SAGE/$CONFIG, $RUN/gaps/gaps_chunk_$i.csv"
VARS FRAMES_$i outputs="chunk_$i" memory="4GB" disk="20GB"
CATEGORY FRAMES_$i frames
RETRY FRAMES_$i 2
JOB OMICRON_$i $HERE/real.sub
VARS OMICRON_$i stage="omicron" args="$i $CONTROL_INI" dir="$chunk" logs="$RUN/logs" memory="8GB" disk="20GB"
VARS OMICRON_$i inputs="frames, segments.txt, control.lcf, $HERE/run_omicron.py, $HERE/omicron_production.ini, $HERE/$CONTROL_INI, $HERE/pack_triggers.py"
VARS OMICRON_$i outputs="omicron_triggers_$i.h5, omicron_control_$i.h5, parameters_$i.txt"
RETRY OMICRON_$i 2
JOB SGNAX_$i $HERE/real.sub
VARS SGNAX_$i stage="sgnax" args="$i" container="sgnax.sif" dir="$chunk" logs="$RUN/logs" memory="4GB" disk="20GB"
VARS SGNAX_$i inputs="frames, $HERE/run_sgnax.sh" outputs="sgnax_$i"
RETRY SGNAX_$i 2
PARENT FRAMES_$i CHILD OMICRON_$i SGNAX_$i
EOF
    match_inputs="$match_inputs, $chunk/injections_$i.csv, $chunk/omicron_triggers_$i.h5"
    match_inputs="$match_inputs, $chunk/omicron_control_$i.h5, $chunk/sgnax_$i"
    chunk_nodes="$chunk_nodes OMICRON_$i SGNAX_$i"
done

cat >> "$DAG" << EOF
JOB MATCH $HERE/real.sub
VARS MATCH stage="match" args="$CHUNKS $CONFIG_NAME" dir="$RESULTS" logs="$RUN/logs" memory="8GB" disk="10GB"
VARS MATCH inputs="$match_inputs"
VARS MATCH outputs="injections.csv, omicron_triggers.h5, omicron_control.h5, sgnax_triggers.h5, results_omicron, results_sgnax"
RETRY MATCH 1
PARENT$chunk_nodes CHILD MATCH
MAXJOBS frames $MAX_FRAMES
EOF

echo "$DAG: $CHUNKS chunks, at most $MAX_FRAMES FRAMES nodes at once; results in $RESULTS"
echo "condor_submit_dag $DAG"
