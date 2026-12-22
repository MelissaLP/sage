#!/bin/bash
# The checks of test_osg_*.sub, one per node of the calibration DAG on the IGWN pool at CIT (README.md, Section 9.2):
#
#   test_osg.sh frames <frame path>   in SAGE's image: /ceph visible, a real C00 frame read, a .gwf written and read
#   test_osg.sh omicron               no container: the igwn environment, Omicron and pyomicron, the CPU's AVX2
#   test_osg.sh sgnax                 in sgnax's image: sgnax-qtransform runs
#
# Each check prints its result and goes on, so one job shows everything that fails.
echo "host $(hostname), $(date), stage $1"
# Python's output into a file is buffered: unbuffered, condor_tail shows how far a job got
export PYTHONUNBUFFERED=1

frames() {
    local frame=$1
    echo "== /ceph inside the container"
    ls -d /ceph/mirror/frames/O3/hoft/L1 || echo "FAILED: /ceph not visible"
    echo "== read the frame (test_frames.py)"
    python test_frames.py "$frame" --channel L1:GDS-CALIB_STRAIN --gps 1250000000
    echo "== write a .gwf as make_injections.py's write_frame does, and read it back"
    python -c "
import numpy as np
from gwpy.timeseries import TimeSeries
name = 'L1:SAGE-INJ_STRAIN'
TimeSeries(np.zeros(16384 * 4), t0=1250000000, sample_rate=16384, name=name, channel=name).write('test.gwf')
print('written and read back:', TimeSeries.read('test.gwf', name).duration)" || echo "FAILED: .gwf write"
}

omicron() {
    echo "== CPU (Omicron's build needs x86-64-v3, i.e. AVX2)"
    grep -m1 -o -w avx2 /proc/cpuinfo || echo "FAILED: no AVX2"
    echo "== igwn environment (igwn-py311-20261013: the newest with pyomicron)"
    set +u
    source /cvmfs/software.igwn.org/conda/etc/profile.d/conda.sh && conda activate igwn-py311-20261013 || echo "FAILED: conda"
    which omicron || echo "FAILED: no omicron"
    python -c "import omicron; print('pyomicron', omicron.__version__)" || echo "FAILED: pyomicron"
}

sgnax() {
    echo "== sgnax"
    which sgnax-qtransform || echo "FAILED: no sgnax-qtransform"
    sgnax-qtransform --help | head -3
}

case "$1" in
    frames) frames "$2" ;;
    omicron) omicron ;;
    sgnax) sgnax ;;
    *) echo "stage must be frames, omicron or sgnax"; exit 1 ;;
esac
