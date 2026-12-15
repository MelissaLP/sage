#!/bin/bash
# Prepare Omicron's DAG for the simulated frames of make_injections.sub, with the production settings
# (omicron_production.ini). From ldas-grid (CIT), after deepextractorvirgo/omicron_setup/launch_omicron.sh.
# It does not submit: it prints the command.
#
#   bash launch_omicron.sh <run folder>
set -eo pipefail

RUN=$(cd "${1:?usage: launch_omicron.sh <run folder>}" && pwd)
HERE=$(cd "$(dirname "$0")" && pwd)
IGWN=/cvmfs/software.igwn.org/conda
OUT=$RUN/omicron
MEMORY=32000  # MB, for the Omicron jobs
CONDOR=$OUT/condor
mkdir -p "$OUT"

# The frame cache, with the frames' paths here, and the GPS span from their names (L-L1_SAGE-<gps>-<duration>.gwf)
frames=("$RUN"/injections/frames/L-L1_SAGE-*.gwf)
[ -e "${frames[0]}" ] || { echo "no frames in $RUN/injections/frames"; exit 1; }
printf 'file:%s\n' "${frames[@]}" > "$RUN/sage.lcf"
read -r START END < <(printf '%s\n' "${frames[@]##*/}" | sed 's/\.gwf$//' |
    awk -F- '{s=$3; e=$3+$4; if (NR==1 || s<a) a=s; if (e>b) b=e} END {printf "%d %d\n", a, b}')
echo "${#frames[@]} frames, GPS $START-$END"

# Omicron in the igwn environment, activated in the job so that ROOT finds its headers
cat > "$RUN/run_omicron_wrapper.sh" <<'EOF'
#!/bin/bash
unset CPATH CPLUS_INCLUDE_PATH C_INCLUDE_PATH
export HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR=/tmp/${USER}/matplotlib
source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh
conda activate igwn
exec omicron "$@"
EOF
chmod +x "$RUN/run_omicron_wrapper.sh"

source "$IGWN/etc/profile.d/conda.sh"
conda activate igwn

# --skip-rm keeps Omicron's own trigger files, which match_triggers.py (or pack_triggers.py) reads; so the
# post-processing (merge, ligolw_add, gzip, then removing those files) is skipped: it failed at LLO and is not used
omicron-process GW \
    --gps "$START" "$END" \
    --ifo L1 \
    --output-dir "$OUT" \
    --no-segdb \
    --config-file "$HERE/omicron_production.ini" \
    --cache-file "$RUN/sage.lcf" \
    --file-tag SAGE \
    --skip-rm \
    --skip-postprocessing \
    -vvv \
    --condor-accounting-group ligo.dev.o4.detchar.transient.omicron \
    --condor-command "getenv=False" \
    --condor-command "environment = \"PATH=$IGWN/envs/igwn/bin:/usr/bin:/bin CPATH= CPLUS_INCLUDE_PATH= C_INCLUDE_PATH= HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR=/tmp/melissa.lopez/matplotlib\"" \
    --condor-command "use_x509userproxy=False" \
    --condor-command "use_oauth_services = scitokens" \
    --condor-command "periodic_remove=(JobStatus == 1) && (MemoryUsage >= $MEMORY)" \
    --condor-command 'requirements = (Arch == "X86_64") && (Microarch >= "x86_64-v3")' \
    --executable "$RUN/run_omicron_wrapper.sh" \
    --no-submit

# pyomicron starts at 1 GB, and removes idle jobs that used 7 GB
sed -i -E "s/7G/7000/g; s/MemoryUsage *>= *7000/MemoryUsage >= $MEMORY/g" "$CONDOR"/*.sub
sed -i -E "s/^ *request_memory *=.*/request_memory = $MEMORY/I" "$CONDOR/run_omicron_wrapper.sub"
grep -iH request_memory "$CONDOR"/*.sub
echo
echo "Ready. Submit with:"
echo "  condor_submit_dag $(ls "$CONDOR"/*.dag | head -n 1)"
